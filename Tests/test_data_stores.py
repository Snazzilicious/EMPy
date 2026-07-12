import pytest
import os
import random
import tempfile
import shelve
import pickle
import h5py
import numpy as np
from mpi4py import MPI
from EMPy.storage.data_stores import (
    DataStoreBase,
    DataStoreDistributedMemory,
    DataStoreDistributedDisk,
    DataStoreMPIIO,
    DataStoreHDF5
)

def standard_puts_gets( data_store ):
    
    my_rank = data_store.comm.rank
    n_proc = data_store.comm.size
    capacity = data_store._capacity
    
    random_seed = None
    if my_rank == 0:
        random_seed = random.randint(0, int(1e6))
        print(f"DEBUG: random_seed = {random_seed}")
        
    random_seed = data_store.comm.bcast(random_seed, root=0)
    random_seed *= my_rank
    random.seed(random_seed)

    # Make master list of keys and vals
    n_keys = (capacity+2)*n_proc + n_proc//2
    all_keys_vals = { str(i) : i for i in range(n_keys) }
    
    
    # Test puts #1
    # Each process: put own keys
    my_keys_vals = { str(i) : all_keys_vals[str(i)] for i in range(my_rank,n_keys,n_proc) }
    data_store.collective_put_many( my_keys_vals )
    assert len(data_store._cache) <= capacity
    data_store.flush_cache()
    

    # Test gets #1
    
    # Each process: get picked keys
    my_keys = [ str(i) for i in range( my_rank*capacity, (my_rank+1)*capacity ) ]
    data_store.collective_load_many( set(my_keys) )
    
    assert len(data_store._cache) <= capacity
    # assert each value is correct
    for k in my_keys:
        assert data_store.get_loaded(k) == all_keys_vals[k]


    # Test gets #2
    
    # Each process: get picked keys
    my_keys = [ str(i) for i in range( min( my_rank, capacity ) ) ]
    data_store.collective_load_many( set(my_keys) )
    
    assert len(data_store._cache) <= capacity
    # assert each value is correct
    for k in my_keys:
        assert data_store.get_loaded(k) == all_keys_vals[k]
    

    # Test puts #2

    # Update some keys' values and add new key-val pairs
    n_adtl_keys = 2*n_proc
    all_keys_vals.update({ str(i) : i+10 for i in range(n_keys//2,n_keys) })
    all_keys_vals.update({ str(i) : i+10 for i in range(n_keys,n_keys+2*n_proc) })
    n_keys += n_adtl_keys


    # Each process: put own keys
    n_my_keys = ( n_keys // n_proc ) + int( my_rank < ( n_keys % n_proc ) )
    my_first_key = my_rank * ( n_keys // n_proc ) + min( my_rank, ( n_keys % n_proc ) )
    my_end_key = my_first_key + n_my_keys
    my_new_keys_vals = { str(i) : all_keys_vals[str(i)] for i in range(my_first_key,my_end_key) }

    data_store.collective_put_many( my_new_keys_vals )
    assert len(data_store._cache) <= data_store._capacity
    data_store.flush_cache()
    
    
    # Test gets #3
    
    # Each process: get picked keys
    my_keys = [ str(i) for i in range( my_rank+1, n_keys, (n_keys // capacity)+1 ) ]
    data_store.collective_load_many( set(my_keys) )
    
    assert len(data_store._cache) <= capacity
    # assert each value is correct
    for k in my_keys:
        assert data_store.get_loaded(k) == all_keys_vals[k]
    



# =====================================================================
# 1. Caching Mechanics (Tested via a Mock Subclass of DataStoreBase)
# =====================================================================

class MockLocalStore(DataStoreBase):
    def __init__(self, capacity=5):
        super().__init__(capacity=capacity)
        self.storage = {}

    def _load_implementation(self, keys):
        loaded = {}
        for k in keys:
            if k in self.storage:
                loaded[k] = self.storage[k]
            else:
                raise KeyError(k)
        return loaded

    def _put_implementation(self, keys_vals):
        self.storage.update(keys_vals)


def test_cache_capacity_enforced():
    store = MockLocalStore(capacity=3)
    # Loading 4 keys (exceeding capacity) should raise ValueError
    with pytest.raises(ValueError, match="Cannot cache 4 objects"):
        store.collective_load_many({"a", "b", "c", "d"})


def test_lru_eviction_order():
    store = MockLocalStore(capacity=3)
    store.storage.update({"a": 1, "b": 2, "c": 3, "d": 4})
    
    # Load 3 keys: 'a', 'b', 'c'. Cache: ['a', 'b', 'c']
    store.collective_load_many({"a", "b", "c"})
    # Access 'a' to make it MRU. Cache order: ['b', 'c', 'a']
    store.get_loaded("a")
    
    # Load 'd'. 'b' (LRU) should be evicted. Cache: ['c', 'a', 'd']
    store.collective_load_many({"d"})
    
    # Check current cache
    assert "c" in store._cache or "b" in store._cache
    assert "a" in store._cache
    assert "d" in store._cache
    assert "b" not in store._cache or "c" not in store._cache


def test_dirty_tracking_on_put():
    comm = MPI.COMM_WORLD
    if comm.size > 1:
        pytest.skip("Test only runs with 1 process")

    store = MockLocalStore(capacity=3)
    # Put 'a' and 'b'. They should be in cache and marked dirty.
    store.collective_put_many({"a": 10, "b": 20})
    
    assert store._cache["a"].dirty is True
    assert store._cache["b"].dirty is True
    # Verify they haven't been written to storage yet (capacity not exceeded)
    assert "a" not in store.storage
    assert "b" not in store.storage
    
    # Evict 1 item. 'a' (LRU) should be evicted and written to storage.
    store.evict(1)
    assert "a" not in store._cache
    assert store.storage["a"] == 10
    # 'b' remains in cache and is dirty
    assert "b" in store._cache
    assert store._cache["b"].dirty is True


def test_flush_cache():
    comm = MPI.COMM_WORLD
    if comm.size > 1:
        pytest.skip("Test only runs with 1 process")
    store = MockLocalStore(capacity=3)
    store.collective_put_many({"a": 100, "b": 200})
    
    # Flush cache. All dirty items should be written.
    store.flush_cache()
    
    assert store.storage["a"] == 100
    assert store.storage["b"] == 200
    # They should still be in cache but marked clean (not dirty)
    assert "a" in store._cache
    assert store._cache["a"].dirty is False
    assert "b" in store._cache
    assert store._cache["b"].dirty is False


def test_clear_cache():
    comm = MPI.COMM_WORLD
    if comm.size > 1:
        pytest.skip("Test only runs with 1 process")
    store = MockLocalStore(capacity=3)
    store.collective_put_many({"a": 1000, "b": 2000})
    
    # Clear cache. Dirty items should be written, cache should be empty.
    store.clear_cache()
    
    assert len(store._cache) == 0
    assert store.storage["a"] == 1000
    assert store.storage["b"] == 2000


# =====================================================================
# 2. Distributed Memory Tests
# =====================================================================

def test_consistent_hashing():
    comm = MPI.COMM_WORLD
    store = DataStoreDistributedMemory(comm=comm, capacity=5)
    
    # Consistent hashing should yield the same owner rank for all processes
    keys = ["key_one", "key_two", "key_three", "another_key", "test_key"]
    for key in keys:
        owner_from_current_rank = store.owner_rank(key)
        # Allgather to ensure all processes got the same result
        owners = comm.allgather(owner_from_current_rank)
        assert len(set(owners)) == 1
        assert 0 <= owners[0] < comm.size


def test_cross_process_load_and_put():
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        pytest.skip("Test requires at least 2 processes")
        
    store = DataStoreDistributedMemory(comm=comm, capacity=5)
    
    # Setup data where key owners differ from writers/readers
    my_rank = comm.rank
    next_rank = (my_rank + 1) % comm.size
    
    # Target keys that belong to next_rank
    target_key = None
    i = 0
    while True:
        key = f"key_{i}"
        if store.owner_rank(key) == next_rank:
            target_key = key
            break
        i += 1

    # Put key owned by next_rank
    val_to_put = my_rank * 100
    store.collective_put_many({target_key: val_to_put})
    store.flush_cache()
    
    # Collective load of all targeted keys
    all_target_keys = comm.allgather(target_key)
    keys_to_get = [ target_key ] + all_target_keys[:store._capacity-1]
    store.collective_load_many(set(keys_to_get))
    
    # Read the value loaded from the next rank
    loaded_val = store.get_loaded(target_key)
    assert loaded_val == val_to_put


def test_distributed_memory_full_workflow():
    comm = MPI.COMM_WORLD
    store = DataStoreDistributedMemory(comm=comm, capacity=5)
    standard_puts_gets( store )



# =====================================================================
# 3. Distributed Disk Store Tests
# =====================================================================


def test_disk_persistence():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    
    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    db_path = os.path.join(temp_dir, f"db_{my_rank}")
    
    # Instantiate, write data and close
    store = DataStoreDistributedDisk(db_path, comm=comm, capacity=5)
    store.collective_put_many({f"persist_{my_rank}": my_rank})
    store.flush_cache()
    store.close()
    
    # Re-open and verify persistence
    store_new = DataStoreDistributedDisk(db_path, comm=comm, capacity=5)
    store_new.collective_load_many({f"persist_{my_rank}"})
    assert store_new.get_loaded(f"persist_{my_rank}") == my_rank
    store_new.close()
    
    # Cleanup
    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)


def test_distributed_disk_full_workflow():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank

    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    db_path = os.path.join(temp_dir, f"db_{my_rank}")

    store = DataStoreDistributedDisk(db_path, comm=comm, capacity=5)
    standard_puts_gets( store )

    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)

# =====================================================================
# 4. MPI-IO Shared File Tests
# =====================================================================

def test_mismatched_operations_alignment():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    
    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, "mpiio_test.dat")
    
    # Rank 0 puts a key, other ranks put nothing
    store = DataStoreMPIIO(file_path, comm=comm, max_object_size=1000, capacity=5)
    
    put_data = {f"k_{my_rank}": my_rank} if my_rank == 0 else {}
    store.collective_put_many(put_data)
    store.flush_cache()
    
    # Rank 0 loads the key, other ranks load nothing
    load_keys = {f"k_0"} if my_rank == 0 else set()
    store.collective_load_many(load_keys)
    
    if my_rank == 0:
        assert store.get_loaded("k_0") == 0
        
    store.close()
    
    # Cleanup
    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)


def test_offset_alignment_and_synchronization():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    
    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, "mpiio_sync.dat")
    
    store = DataStoreMPIIO(file_path, comm=comm, max_object_size=100, capacity=5)
    
    # Put a key on each rank
    store.collective_put_many({f"key_{my_rank}": my_rank})
    store.flush_cache()
    
    # Check that offsets and sizes are aligned on all ranks
    all_offsets = comm.allgather(store.offsets)
    for r in range(comm.size):
        assert all_offsets[r] == store.offsets
        
    store.close()
    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)


def test_max_object_size_enforced():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    
    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, "mpiio_max.dat")
    
    store = DataStoreMPIIO(file_path, comm=comm, max_object_size=10, capacity=1)
    
    # Put an object that exceeds max_object_size limit
    with pytest.raises(ValueError, match="too large"):
        store.collective_put_many({f"large_key_{my_rank}": "x" * 100})
        store.flush_cache()
        
    store.close()
    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)


def test_binary_pickle_read_write():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    
    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, "mpiio_binary.dat")
    
    store = DataStoreMPIIO(file_path, comm=comm, max_object_size=1000, capacity=5)
    
    # Write a numpy array
    arr = np.array([my_rank, my_rank + 1, my_rank + 2], dtype=np.int32)
    store.collective_put_many({f"arr_{my_rank}": arr})
    store.flush_cache()
    
    # Read back
    store.collective_load_many({f"arr_{my_rank}"})
    np.testing.assert_array_equal(store.get_loaded(f"arr_{my_rank}"), arr)
    
    store.close()
    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)



def test_distributed_mpiio_full_workflow():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank

    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, f"mpiio.bin")

    store = DataStoreMPIIO(file_path, comm=comm, capacity=5)
    standard_puts_gets( store )

    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)


def test_try_to_bypass_cache():
    comm = MPI.COMM_WORLD
    my_rank = comm.rank
    if comm.size < 2:
        pytest.skip("Test requires at least 2 processes")

    temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
    temp_dir = comm.bcast(temp_dir, root=0)
    file_path = os.path.join(temp_dir, f"mpiio.bin")

    store = DataStoreMPIIO(file_path, comm=comm, capacity=5)
    
    if my_rank == 0:
        store.collective_put_many( { "key" : 1 } )
    else:
        store.collective_put_many({})
    store.flush_cache()

    
    if my_rank == 1:
        store.collective_put_many( { "key" : 2 } )
    else:
        store.collective_put_many({})
    store.flush_cache()

    store.collective_load_many( ["key"] )

    assert store.get_loaded( "key" ) == 2

    comm.Barrier()
    if my_rank == 0:
        import shutil
        shutil.rmtree(temp_dir)



# =====================================================================
# 5. HDF5 Storage Tests
# =====================================================================

# def test_parallel_dataset_creation():
#     comm = MPI.COMM_WORLD
#     my_rank = comm.rank
    
#     temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
#     temp_dir = comm.bcast(temp_dir, root=0)
#     file_path = os.path.join(temp_dir, "hdf5_test.h5")
    
#     store = DataStoreHDF5(file_path, comm=comm, capacity=5)
    
#     # Put datasets collectively
#     store.collective_put_many({f"h5_key_{my_rank}": my_rank})
#     store.flush_cache()
    
#     # Load them
#     store.collective_load_many({f"h5_key_{my_rank}"})
#     assert store.get_loaded(f"h5_key_{my_rank}") == my_rank
    
#     store.close()
#     comm.Barrier()
#     if my_rank == 0:
#         import shutil
#         shutil.rmtree(temp_dir)


# def test_dataset_overwrite_prevention():
#     comm = MPI.COMM_WORLD
#     my_rank = comm.rank
#     if comm.size < 2:
#         pytest.skip("Test requires at least 2 processes")
        
#     temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
#     temp_dir = comm.bcast(temp_dir, root=0)
#     file_path = os.path.join(temp_dir, "hdf5_overwrite.h5")
    
#     store = DataStoreHDF5(file_path, comm=comm, capacity=5)
    
#     # Ranks write different keys and distinct data values
#     store.collective_put_many({f"unique_key_{my_rank}": f"data_from_{my_rank}"})
#     store.flush_cache()
    
#     # Load back the data
#     store.collective_load_many({f"unique_key_{my_rank}"})
#     # Ensure they did not overwrite each other's datasets due to variable leakage
#     assert store.get_loaded(f"unique_key_{my_rank}") == f"data_from_{my_rank}"
    
#     store.close()
#     comm.Barrier()
#     if my_rank == 0:
#         import shutil
#         shutil.rmtree(temp_dir)


# def test_dataset_dynamic_resize():
#     comm = MPI.COMM_WORLD
#     my_rank = comm.rank
    
#     temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
#     temp_dir = comm.bcast(temp_dir, root=0)
#     file_path = os.path.join(temp_dir, "hdf5_resize.h5")
    
#     store = DataStoreHDF5(file_path, comm=comm, capacity=5)
    
#     # Write a small item
#     store.collective_put_many({f"resize_key_{my_rank}": "short"})
#     store.flush_cache()
    
#     # Write a larger item to the same key, which triggers resize in _put_implementation
#     store.collective_put_many({f"resize_key_{my_rank}": "a" * 1000})
#     store.flush_cache()
    
#     # Read back and verify size and content
#     store.collective_load_many({f"resize_key_{my_rank}"})
#     assert store.get_loaded(f"resize_key_{my_rank}") == "a" * 1000
    
#     store.close()
#     comm.Barrier()
#     if my_rank == 0:
#         import shutil
#         shutil.rmtree(temp_dir)


# def test_hdf5_full_workflow():
#     comm = MPI.COMM_WORLD
#     my_rank = comm.rank

#     temp_dir = tempfile.mkdtemp() if my_rank == 0 else None
#     temp_dir = comm.bcast(temp_dir, root=0)
#     file_path = os.path.join(temp_dir, f"hdf5.h5")

#     store = DataStoreHDF5(file_path, comm=comm, capacity=5)
#     standard_puts_gets( store )

#     comm.Barrier()
#     if my_rank == 0:
#         import shutil
#         shutil.rmtree(temp_dir)
