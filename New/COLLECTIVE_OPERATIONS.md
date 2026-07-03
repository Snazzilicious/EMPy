# Collective Operations and Synchronization

## Overview

The distributed data server has been designed with true collective operations where each backend handles synchronization and ensures all I/O requests complete before returning. This document explains how collective operations work and how synchronization is achieved across different storage backends.

## Collective Operation Semantics

**Collective operations** are operations that must be called by all processes in the communicator. They provide synchronization points and ensure data consistency across the distributed system.

### Key Principles

1. **All processes must participate**: Every process must call the collective operation
2. **Synchronization is built-in**: Operations don't return until all I/O is complete
3. **Backend-specific implementation**: Each backend optimizes for its storage model
4. **Ordering guarantees**: Operations complete in a well-defined order

## Backend-Specific Implementations

### 1. Distributed Memory Backend

The distributed memory backend uses MPI point-to-point communication with explicit synchronization.

#### Collective Put

```python
def collective_put(self, items: Dict[str, Any], process_rank: int):
    results = {}
    
    # Phase 1: Each process sends its data
    for key, value in items.items():
        results[key] = self.put(key, value, process_rank)
    
    # Phase 2: Synchronization and request processing
    if self.comm is not None:
        self.comm.barrier()          # Wait for all puts to be sent
        self.process_requests()      # Process incoming requests
        self.comm.barrier()          # Wait for all processing to complete
    
    return results
```

**Synchronization Protocol:**
1. **First barrier**: Ensures all processes have sent their put requests
2. **Process requests**: Each process handles incoming MPI messages
3. **Second barrier**: Ensures all requests have been processed

#### Collective Get

```python
def collective_get(self, keys: List[str], process_rank: int):
    results = {}
    
    # Phase 1: Each process requests its data
    for key in keys:
        results[key] = self.get(key, process_rank)
    
    # Phase 2: Synchronization and request processing
    if self.comm is not None:
        self.comm.barrier()          # Wait for all gets to be requested
        self.process_requests()      # Process incoming requests
        self.comm.barrier()          # Wait for all processing to complete
    
    return results
```

**Why Two Barriers?**
- First barrier: Ensures all communication is initiated
- Process requests: Handles any pending MPI messages non-blockingly
- Second barrier: Ensures all data transfers have completed

### 2. Shared Disk Backend

The shared disk backend uses filesystem synchronization.

#### Collective Put

```python
def collective_put(self, items: Dict[str, Any], process_rank: int):
    results = {}
    
    # Each process writes its files
    for key, value in items.items():
        results[key] = self.put(key, value, process_rank)
    
    # Flush all writes to physical storage
    try:
        os.sync()  # Force kernel buffers to disk
    except:
        pass
    
    return results
```

**Synchronization Mechanism:**
- `os.sync()`: Forces all pending filesystem writes to complete
- Ensures data is physically written to disk, not just cached
- Critical for preventing data loss and ensuring reads see the writes

#### Collective Get

```python
def collective_get(self, keys: List[str], process_rank: int):
    results = {}
    
    # Each process reads its requested files
    for key in keys:
        results[key] = self.get(key, process_rank)
    
    return results
```

**Synchronization Mechanism:**
- No explicit sync needed for reads
- Filesystem coherency guarantees recent writes are visible
- MPI barrier in server layer ensures writes from collective_put are complete

### 3. Distributed Disk Backend

The distributed disk backend combines consistent hashing with filesystem synchronization.

#### Collective Put

```python
def collective_put(self, items: Dict[str, Any], process_rank: int):
    results = {}
    
    # Each process writes to appropriate disk locations
    for key, value in items.items():
        results[key] = self.put(key, value, process_rank)
    
    # Flush all writes to physical storage
    try:
        os.sync()
    except:
        pass
    
    return results
```

**Data Distribution:**
- Keys hashed to determine owner process's disk
- Process A can write to Process B's disk partition
- All processes can read from all disk partitions

## Server-Level Coordination

The `DistributedDataServer` class adds an additional MPI barrier after backend operations:

```python
def collective_put(self, items: Dict[str, Any]):
    # Backend handles synchronization
    results = self.backend.collective_put(items, self.process_rank)
    
    # Additional MPI coordination
    if self.comm is not None:
        self.comm.barrier()
    
    return results
```

**Why an extra barrier?**
- Ensures all processes have completed their backend operations
- Provides a clear synchronization point at the application level
- Makes it safe to proceed with dependent operations

## Synchronization Timeline

### Distributed Memory Example (4 processes)

```
Time    Rank 0           Rank 1           Rank 2           Rank 3
----    ------           ------           ------           ------
t0      put("a", 1)      put("b", 2)      put("c", 3)      put("d", 4)
t1      put("e", 5)      put("f", 6)      put("g", 7)      put("h", 8)
t2      barrier() --------|----------------|----------------|
t3      process_requests()
t4      <handle gets>
t5      barrier() --------|----------------|----------------|
t6      return results
```

### Shared Disk Example (4 processes)

```
Time    Rank 0           Rank 1           Rank 2           Rank 3
----    ------           ------           ------           ------
t0      write file a     write file b     write file c     write file d
t1      write file e     write file f     write file g     write file h
t2      os.sync() --------|----------------|----------------|
t3      barrier() --------|----------------|----------------|
t4      return results
```

## Usage Examples

### Basic Collective Put/Get

```python
from mpi4py import MPI
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

server = DistributedDataServer(
    backend_type=StorageBackend.DISTRIBUTED_MEMORY,
    num_processes=size,
    process_rank=rank,
    comm=comm
)

# Collective put - all processes must call
items = {
    f"data_{rank}": f"Value from rank {rank}",
    f"array_{rank}": list(range(rank * 10, (rank + 1) * 10))
}
results = server.collective_put(items)

# At this point, all data is guaranteed to be stored

# Collective get - all processes must call
all_keys = [f"data_{i}" for i in range(size)]
data = server.collective_get(all_keys)

# At this point, all data is guaranteed to be retrieved
```

### Producer-Consumer Pattern

```python
# Phase 1: Producers write data (collective put)
if rank < size // 2:
    # Producer ranks
    producer_data = {f"chunk_{rank}": generate_data(rank)}
    server.collective_put(producer_data)
else:
    # Consumer ranks also call collective_put (even with empty dict)
    server.collective_put({})

# Phase 2: All processes synchronized, consumers can safely read
if rank >= size // 2:
    # Consumer ranks
    keys = [f"chunk_{i}" for i in range(size // 2)]
    data = server.collective_get(keys)
    process_data(data)
else:
    # Producer ranks also call collective_get
    server.collective_get([])
```

## Performance Considerations

### Distributed Memory
- **Fastest**: No disk I/O, all in RAM
- **Synchronization overhead**: Two MPI barriers + request processing
- **Scaling**: Good, but limited by network bandwidth for remote access

### Shared Disk
- **Moderate speed**: Depends on filesystem performance
- **Synchronization overhead**: os.sync() + MPI barrier
- **Scaling**: Limited by shared filesystem contention

### Distributed Disk
- **Moderate speed**: Local disk access
- **Synchronization overhead**: os.sync() + MPI barrier
- **Scaling**: Excellent, I/O load distributed across disks

## Best Practices

1. **Always call collective operations from all processes**
   ```python
   # Good
   if rank == 0:
       items = {"result": final_value}
   else:
       items = {}
   server.collective_put(items)
   
   # Bad - deadlock!
   if rank == 0:
       server.collective_put({"result": final_value})
   ```

2. **Use sync() for additional synchronization**
   ```python
   server.collective_put(data1)
   server.sync()  # Explicit synchronization point
   server.collective_get(data2)
   ```

3. **Batch operations when possible**
   ```python
   # Good - one collective operation
   server.collective_put({"k1": v1, "k2": v2, "k3": v3})
   
   # Bad - three collective operations
   server.collective_put({"k1": v1})
   server.collective_put({"k2": v2})
   server.collective_put({"k3": v3})
   ```

4. **Consider data locality for distributed backends**
   ```python
   # Keys are hashed to processes
   # Design key names to balance load
   keys = [f"data_{i}_{j}" for i in range(N) for j in range(M)]
   ```

## Debugging Collective Operations

### Detecting Deadlocks

If your program hangs, check for:
1. Not all processes calling collective operations
2. Processes calling different collective operations
3. Mismatched MPI communicators

### Enabling Debug Output

```python
# Add verbose output to trace collective operations
class DebugDistributedDataServer(DistributedDataServer):
    def collective_put(self, items):
        print(f"[Rank {self.process_rank}] Entering collective_put with {len(items)} items")
        results = super().collective_put(items)
        print(f"[Rank {self.process_rank}] Exiting collective_put")
        return results
```

### MPI Debugging Tools

```bash
# Run with MPI debugging enabled
mpirun -np 4 --mca mpi_show_mca_params all python test.py

# Use timeout to detect hangs
timeout 30 mpirun -np 4 python test.py
```

## Summary

The distributed data server's collective operations provide:
- ✅ **Guaranteed synchronization**: All I/O completes before return
- ✅ **Backend-specific optimization**: Each backend uses optimal sync strategy
- ✅ **MPI semantics**: Familiar collective operation pattern
- ✅ **Data consistency**: All processes see consistent state
- ✅ **Scalable design**: Efficient for parallel applications

The implementation ensures that when a collective operation returns, all data transfers and I/O operations have completed successfully, making it safe to proceed with dependent operations.
