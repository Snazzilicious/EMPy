"""
Test script for DistributedDataServer with MPI support.

This script demonstrates how to use the DistributedDataServer class
in an MPI environment. Run with: mpirun -np 4 python test_distributed_data_server.py

If MPI is not available, it will run in single-process mode.
"""

try:
    from mpi4py import MPI
    HAS_MPI = True
except ImportError:
    HAS_MPI = False
    print("Warning: mpi4py not found. Running in single-process mode.")

from distributed_data_server import DistributedDataServer, StorageBackend
import numpy as np


def test_distributed_memory_backend():
    """Test distributed memory backend with MPI and cross-process communication."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        comm = None
        rank = 0
        size = 1
    
    print(f"[Rank {rank}] Testing Distributed Memory Backend with Cross-Process Communication")
    
    # Create server
    server = DistributedDataServer(
        backend_type=StorageBackend.DISTRIBUTED_MEMORY,
        num_processes=size,
        process_rank=rank,
        comm=comm
    )
    
    # Each process stores data with various keys
    # Due to consistent hashing, these keys will be distributed across processes
    items = {
        f"data_from_rank_{rank}_key_a": f"Value A from rank {rank}",
        f"data_from_rank_{rank}_key_b": f"Value B from rank {rank}",
        f"array_from_rank_{rank}": list(range(rank * 10, (rank + 1) * 10)),
        f"dict_from_rank_{rank}": {"source_rank": rank, "status": "active", "data": rank * 100}
    }
    
    results = server.collective_put(items)
    print(f"[Rank {rank}] Put {sum(results.values())} items successfully")
    
    # Synchronize to ensure all puts are complete
    server.sync()
    
    if HAS_MPI and size > 1:
        # Now each process tries to retrieve data from ALL processes
        # This demonstrates cross-process get operations
        all_keys = []
        for r in range(size):
            all_keys.extend([
                f"data_from_rank_{r}_key_a",
                f"array_from_rank_{r}"
            ])
        
        # Retrieve data - some will be local, some will require MPI communication
        retrieved_data = server.collective_get(all_keys)
        
        # Count how many keys were successfully retrieved
        successful = sum(1 for v in retrieved_data.values() if v is not None)
        print(f"[Rank {rank}] Retrieved {successful}/{len(all_keys)} items from distributed memory")
        
        # Verify we can access data from other ranks
        if rank == 0 and size > 1:
            # Rank 0 tries to get data that was put by rank 1
            other_rank_data = retrieved_data.get(f"data_from_rank_1_key_a")
            if other_rank_data is not None:
                print(f"[Rank {rank}] Successfully retrieved data from rank 1: {other_rank_data}")
            else:
                print(f"[Rank {rank}] Warning: Could not retrieve data from rank 1")
    else:
        # Single process mode - just retrieve our own data
        keys = list(items.keys())
        data = server.collective_get(keys)
        print(f"[Rank {rank}] Retrieved {len(data)} items (single process mode)")
    
    # Cleanup
    server.clear()
    server.sync()
    print(f"[Rank {rank}] Distributed memory test completed\n")


def test_shared_disk_backend():
    """Test shared disk backend with MPI."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        comm = None
        rank = 0
        size = 1
    
    print(f"[Rank {rank}] Testing Shared Disk Backend")
    
    # Create server
    server = DistributedDataServer(
        backend_type=StorageBackend.SHARED_DISK,
        num_processes=size,
        process_rank=rank,
        comm=comm,
        base_path="./test_shared_storage"
    )
    
    # Each process writes different data
    items = {
        f"shared_data_{rank}": f"This is data from process {rank}",
        f"shared_matrix_{rank}": [[rank, rank+1], [rank+2, rank+3]]
    }
    
    results = server.collective_put(items)
    print(f"[Rank {rank}] Put results: {results}")
    
    # Synchronize to ensure all writes are complete
    server.sync()
    
    # Each process can read all data from shared disk
    all_keys = [f"shared_data_{i}" for i in range(size)]
    data = server.collective_get(all_keys)
    print(f"[Rank {rank}] Retrieved shared data: {data}")
    
    # Only rank 0 cleans up
    if rank == 0:
        server.clear()
    
    server.sync()
    print(f"[Rank {rank}] Shared disk test completed\n")


def test_distributed_disk_backend():
    """Test distributed disk backend with MPI."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        comm = None
        rank = 0
        size = 1
    
    print(f"[Rank {rank}] Testing Distributed Disk Backend")
    
    # Create server
    server = DistributedDataServer(
        backend_type=StorageBackend.DISTRIBUTED_DISK,
        num_processes=size,
        process_rank=rank,
        comm=comm,
        base_path="./test_distributed_storage"
    )
    
    # Each process writes data (will be distributed via consistent hashing)
    items = {
        f"distributed_key_{rank}_a": f"Process {rank} data A",
        f"distributed_key_{rank}_b": f"Process {rank} data B",
        f"distributed_vector_{rank}": [rank * i for i in range(5)]
    }
    
    results = server.collective_put(items)
    print(f"[Rank {rank}] Put results: {results}")
    
    # Synchronize
    server.sync()
    
    # Each process reads some data (may be stored on different physical disks)
    keys = [f"distributed_key_{i}_a" for i in range(size)]
    data = server.collective_get(keys)
    print(f"[Rank {rank}] Retrieved distributed data: {data}")
    
    # Only rank 0 cleans up
    if rank == 0:
        server.clear()
    
    server.sync()
    print(f"[Rank {rank}] Distributed disk test completed\n")


def test_collective_operations():
    """Test collective operations with large datasets."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        comm = None
        rank = 0
        size = 1
    
    print(f"[Rank {rank}] Testing Collective Operations")
    
    server = DistributedDataServer(
        backend_type=StorageBackend.SHARED_DISK,
        num_processes=size,
        process_rank=rank,
        comm=comm,
        base_path="./test_collective_storage"
    )
    
    # Each process creates multiple items
    num_items = 5
    items = {}
    for i in range(num_items):
        key = f"rank_{rank}_item_{i}"
        value = {
            "rank": rank,
            "item_id": i,
            "data": list(range(i * 10, (i + 1) * 10)),
            "metadata": {"created_by": rank, "size": 10}
        }
        items[key] = value
    
    # Collective put
    put_results = server.collective_put(items)
    successful_puts = sum(1 for v in put_results.values() if v)
    print(f"[Rank {rank}] Successfully stored {successful_puts}/{num_items} items")
    
    # Synchronize
    server.sync()
    
    # Collective get - each process reads all data
    all_keys = [f"rank_{r}_item_{i}" for r in range(size) for i in range(num_items)]
    get_results = server.collective_get(all_keys)
    successful_gets = sum(1 for v in get_results.values() if v is not None)
    print(f"[Rank {rank}] Successfully retrieved {successful_gets}/{len(all_keys)} items")
    
    # Test exists
    test_key = f"rank_0_item_0"
    exists = server.exists(test_key)
    print(f"[Rank {rank}] Key '{test_key}' exists: {exists}")
    
    # Collective delete - each process deletes its own items
    delete_keys = list(items.keys())
    delete_results = server.collective_delete(delete_keys)
    successful_deletes = sum(1 for v in delete_results.values() if v)
    print(f"[Rank {rank}] Successfully deleted {successful_deletes}/{len(delete_keys)} items")
    
    # Final cleanup
    if rank == 0:
        server.clear()
    
    server.sync()
    print(f"[Rank {rank}] Collective operations test completed\n")


def test_large_data():
    """Test with larger data objects."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
    else:
        comm = None
        rank = 0
        size = 1
    
    print(f"[Rank {rank}] Testing Large Data Objects")
    
    server = DistributedDataServer(
        backend_type=StorageBackend.DISTRIBUTED_DISK,
        num_processes=size,
        process_rank=rank,
        comm=comm,
        base_path="./test_large_data_storage"
    )
    
    # Create large data objects
    large_array = list(range(rank * 1000, (rank + 1) * 1000))
    large_dict = {f"key_{i}": f"value_{i}" for i in range(100)}
    
    items = {
        f"large_array_{rank}": large_array,
        f"large_dict_{rank}": large_dict,
        f"nested_structure_{rank}": {
            "arrays": [list(range(10)) for _ in range(10)],
            "dicts": [{"id": i, "data": list(range(i, i+5))} for i in range(10)]
        }
    }
    
    # Store large data
    results = server.collective_put(items)
    print(f"[Rank {rank}] Stored {sum(results.values())} large objects")
    
    # Retrieve and verify
    keys = list(items.keys())
    retrieved = server.collective_get(keys)
    
    # Simple verification
    array_match = retrieved[f"large_array_{rank}"] == large_array
    dict_match = retrieved[f"large_dict_{rank}"] == large_dict
    print(f"[Rank {rank}] Data verification - Array: {array_match}, Dict: {dict_match}")
    
    # Cleanup
    if rank == 0:
        server.clear()
    
    server.sync()
    print(f"[Rank {rank}] Large data test completed\n")


def main():
    """Run all tests."""
    if HAS_MPI:
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        print(f"Running with MPI: {size} processes (rank {rank})")
    else:
        rank = 0
        size = 1
        print("Running in single-process mode (no MPI)")
    
    print("=" * 60)
    print("DistributedDataServer Test Suite")
    print("=" * 60)
    
    # Run tests
    test_distributed_memory_backend()
    
    if HAS_MPI:
        comm.barrier()
    
    test_shared_disk_backend()
    
    if HAS_MPI:
        comm.barrier()
    
    test_distributed_disk_backend()
    
    if HAS_MPI:
        comm.barrier()
    
    test_collective_operations()
    
    if HAS_MPI:
        comm.barrier()
    
    test_large_data()
    
    if rank == 0:
        print("=" * 60)
        print("All tests completed successfully!")
        print("=" * 60)


if __name__ == "__main__":
    main()
