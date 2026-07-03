# Distributed Memory Backend Architecture

## Overview

The `DistributedMemoryBackend` implements a true distributed memory system where each process maintains its own in-memory storage, but any process can access data stored on any other process through MPI point-to-point communication.

## Key Features

### 1. Consistent Hashing

Keys are distributed across processes using MD5-based consistent hashing:

```python
key_hash = int(hashlib.md5(key.encode()).hexdigest(), 16)
owner_rank = key_hash % num_processes
```

**Benefits:**
- Deterministic: Same key always maps to same process
- Load balancing: Keys are evenly distributed
- Transparent: Client doesn't need to know which process owns the data

### 2. Cross-Process Communication

The backend uses MPI point-to-point communication with a request-response pattern:

#### Put Operation
```
Process A                    Process B (owner)
    |                               |
    |------ PUT request ----------->|
    |    (key, value, tag=1)        |
    |                               | Store locally
    |<----- ACK response -----------|
    |         (tag=2)               |
```

#### Get Operation
```
Process A                    Process B (owner)
    |                               |
    |------ GET request ----------->|
    |      (key, tag=1)             |
    |                               | Retrieve locally
    |<---- Value response ----------|
    |         (tag=3)               |
```

#### Delete Operation
```
Process A                    Process B (owner)
    |                               |
    |------ DELETE request -------->|
    |      (key, tag=1)             |
    |                               | Delete locally
    |<----- ACK response -----------|
    |         (tag=2)               |
```

### 3. Message Tags

The implementation uses specific MPI tags to distinguish message types:
- **Tag 1**: Request messages (put/get/delete)
- **Tag 2**: Acknowledgment responses (for put/delete)
- **Tag 3**: Data responses (for get)

### 4. Request Processing

The `process_requests()` method handles incoming requests:

```python
def process_requests(self):
    # Non-blocking check for incoming messages
    status = self.comm.iprobe(source=ANY_SOURCE, tag=1)
    
    while status:
        # Receive and process request
        request = self.comm.recv(source=status.source, tag=1)
        
        if request['operation'] == 'put':
            # Store data and send acknowledgment
            ...
        elif request['operation'] == 'get':
            # Retrieve data and send response
            ...
        elif request['operation'] == 'delete':
            # Delete data and send acknowledgment
            ...
```

**Note:** In the current synchronous implementation, requests are processed during collective operations when all processes reach a barrier. For asynchronous operation, `process_requests()` could be called periodically or run in a separate thread.

## Example Usage

### Multi-Process Scenario

```python
from mpi4py import MPI
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Create distributed memory server
server = DistributedDataServer(
    backend_type=StorageBackend.DISTRIBUTED_MEMORY,
    num_processes=size,
    process_rank=rank,
    comm=comm
)

# Process 0 stores data (may go to any process based on hashing)
if rank == 0:
    server.put("shared_key_1", "Important data")
    server.put("shared_key_2", [1, 2, 3, 4, 5])

# Synchronize
server.sync()

# Process 1 can retrieve data stored by process 0
if rank == 1:
    data1 = server.get("shared_key_1")  # Automatically retrieves from owner
    data2 = server.get("shared_key_2")
    print(f"Process 1 retrieved: {data1}, {data2}")
```

### Data Flow Example

Given 4 processes and keys distributed via consistent hashing:

```
Key: "data_A" -> hash % 4 = 0 (stored on process 0)
Key: "data_B" -> hash % 4 = 2 (stored on process 2)
Key: "data_C" -> hash % 4 = 1 (stored on process 1)
Key: "data_D" -> hash % 4 = 3 (stored on process 3)
```

When process 1 calls `get("data_B")`:
1. Determines owner: `hash("data_B") % 4 = 2`
2. Sends MPI request to process 2
3. Process 2 retrieves data from local storage
4. Process 2 sends data back to process 1
5. Process 1 receives and returns the data

## Performance Considerations

### Advantages
- **Zero disk I/O**: All operations in memory
- **Scalable**: Load distributed across processes
- **Fast local access**: Data owned by current process accessed directly
- **Flexible**: Any process can access any data

### Limitations
- **Non-persistent**: Data lost if process terminates
- **Network overhead**: Remote access requires MPI communication
- **Memory constraints**: Limited by available RAM per process
- **Synchronous**: Current implementation uses blocking MPI operations

## Synchronization

Collective operations include implicit synchronization barriers:

```python
def collective_put(self, items):
    # Each process puts its items
    for key, value in items.items():
        self.backend.put(key, value, self.process_rank)
    
    # Wait for all processes to complete
    if self.comm is not None:
        self.comm.barrier()
```

This ensures:
- All puts complete before any process proceeds
- Data consistency across processes
- Safe subsequent collective gets

## Comparison with Other Backends

| Feature | Distributed Memory | Shared Disk | Distributed Disk |
|---------|-------------------|-------------|------------------|
| Storage | RAM | Shared filesystem | Local disks |
| Persistence | No | Yes | Yes |
| Speed | Fastest | Medium | Medium |
| Scalability | Good | Limited | Excellent |
| I/O | None | High contention | Balanced |
| Cross-process access | MPI | Filesystem | Filesystem |

## Future Enhancements

Potential improvements for the distributed memory backend:

1. **Asynchronous Operations**
   - Non-blocking MPI operations
   - Background thread for request processing
   - Overlap communication and computation

2. **Caching**
   - Local cache for frequently accessed remote data
   - Invalidation protocol for consistency

3. **Replication**
   - Store copies on multiple processes
   - Improved reliability and read performance

4. **Dynamic Load Balancing**
   - Migrate keys between processes based on access patterns
   - Virtual nodes for better distribution

5. **Compression**
   - Compress data before MPI transmission
   - Reduce network overhead for large objects

6. **One-sided Communication**
   - Use MPI RMA (Remote Memory Access)
   - Lower latency for remote access

## Error Handling

The implementation includes error handling for:

- **MPI communication failures**: Caught and reported
- **Key not found**: Returns `None`
- **Invalid operations**: Returns `False`
- **Process crashes**: Unrecoverable (data loss)

## Thread Safety

**Current implementation is NOT thread-safe.** For multi-threaded applications:

1. Use MPI thread support: `MPI.Init_thread(MPI.THREAD_MULTIPLE)`
2. Add locks around MPI operations
3. Or use process-based parallelism only

## Debugging Tips

Enable verbose output to trace cross-process operations:

```python
# In the backend implementation
print(f"[Rank {self.rank}] Putting key '{key}' on rank {owner_rank}")
print(f"[Rank {self.rank}] Getting key '{key}' from rank {owner_rank}")
```

Use MPI debugging tools:
- `mpirun -np 4 xterm -e gdb python test.py`
- Intel MPI: Use `-gtool` option
- Valgrind with MPI: `mpirun -np 4 valgrind python test.py`

## Best Practices

1. **Always use barriers after collective operations** to ensure consistency
2. **Batch operations when possible** to reduce MPI overhead
3. **Avoid frequent small transfers** - use larger data structures
4. **Monitor memory usage** per process to avoid swapping
5. **Profile MPI communication** to identify bottlenecks
6. **Test with different process counts** to verify scalability

## Summary

The distributed memory backend provides a high-performance, distributed key-value store in RAM with transparent cross-process access via MPI. It's ideal for applications requiring fast temporary storage with data sharing across parallel processes, such as:

- Iterative algorithms with intermediate results
- Distributed caching systems
- Inter-process communication in HPC applications
- Shared state in parallel simulations
