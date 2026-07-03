# Distributed Data Server

A generic Python distributed data server that supports collective get/put operations for multiple objects. The class is designed to work with different storage backends: distributed memory, shared disk, or distributed disk.

## Features

- **Multiple Storage Backends**:
  - **Distributed Memory**: Each process maintains its own in-memory storage
  - **Shared Disk**: All processes share a common filesystem location
  - **Distributed Disk**: Data is partitioned across process-specific directories using consistent hashing

- **Collective Operations**: Support for batch put/get/delete operations
- **MPI Integration**: Optional MPI support for parallel applications
- **Flexible Serialization**: Pickle or JSON serialization for disk-based backends
- **Type Safety**: Full type hints for better IDE support
- **Atomic Writes**: Safe concurrent writes using temporary files

## Installation

No special dependencies are required for basic usage. For MPI support:

```bash
pip install mpi4py
```

## Quick Start

### Basic Usage (Single Process)

```python
from distributed_data_server import DistributedDataServer, StorageBackend

# Create a server with distributed memory backend
server = DistributedDataServer(
    backend_type=StorageBackend.DISTRIBUTED_MEMORY,
    num_processes=1,
    process_rank=0
)

# Single put/get
server.put("my_key", "my_value")
result = server.get("my_key")
print(result)  # Output: my_value

# Collective put (multiple items at once)
items = {
    "data_1": [1, 2, 3, 4, 5],
    "data_2": {"name": "test", "value": 42},
    "data_3": "string data"
}
put_results = server.collective_put(items)

# Collective get (multiple keys at once)
keys = ["data_1", "data_2", "data_3"]
get_results = server.collective_get(keys)
print(get_results)
```

### MPI Usage (Multi-Process)

```python
from mpi4py import MPI
from distributed_data_server import DistributedDataServer, StorageBackend

# Get MPI communicator
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Create server with shared disk backend
server = DistributedDataServer(
    backend_type=StorageBackend.SHARED_DISK,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    base_path="./shared_storage"
)

# Each process stores its own data
items = {
    f"proc_{rank}_data": f"Data from process {rank}",
    f"proc_{rank}_array": list(range(rank * 10, (rank + 1) * 10))
}
server.collective_put(items)

# Synchronize all processes
server.sync()

# Any process can read all data
all_keys = [f"proc_{i}_data" for i in range(size)]
data = server.collective_get(all_keys)
print(f"Rank {rank} retrieved: {data}")
```

## Storage Backends

### 1. Distributed Memory Backend

Each process maintains its own in-memory dictionary, but can access data from other processes via MPI communication. Keys are distributed across processes using consistent hashing, enabling true distributed memory with cross-process get/put operations.

```python
server = DistributedDataServer(
    backend_type=StorageBackend.DISTRIBUTED_MEMORY,
    num_processes=4,
    process_rank=0,
    comm=comm  # MPI communicator (required for cross-process access)
)
```

**Features**:
- Consistent hashing distributes keys across processes
- Any process can get/put data to any other process via MPI
- Point-to-point communication for efficient data transfer
- Automatically routes requests to the owning process

**Use Case**: Fast temporary storage, distributed caching, inter-process data exchange without disk I/O

### 2. Shared Disk Backend

All processes read/write to the same directory on a shared filesystem (e.g., NFS, Lustre).

```python
server = DistributedDataServer(
    backend_type=StorageBackend.SHARED_DISK,
    num_processes=4,
    process_rank=0,
    comm=comm,
    base_path="./shared_storage",
    serializer="pickle"  # or "json"
)
```

**Use Case**: Shared data access, checkpoint/restart, inter-process communication

### 3. Distributed Disk Backend

Data is partitioned across process-specific directories using consistent hashing. Each key is deterministically assigned to a specific process's disk.

```python
server = DistributedDataServer(
    backend_type=StorageBackend.DISTRIBUTED_DISK,
    num_processes=4,
    process_rank=0,
    comm=comm,
    base_path="./distributed_storage",
    serializer="pickle"  # or "json"
)
```

**Use Case**: Load balancing, distributed storage systems, scalable I/O

## API Reference

### Class: DistributedDataServer

#### Constructor

```python
DistributedDataServer(
    backend_type: StorageBackend,
    num_processes: int,
    process_rank: int,
    comm=None,
    **backend_kwargs
)
```

**Parameters**:
- `backend_type`: Type of storage backend (enum)
- `num_processes`: Total number of processes
- `process_rank`: Current process rank (0 to num_processes-1)
- `comm`: MPI communicator (optional)
- `**backend_kwargs`: Backend-specific arguments (e.g., `base_path`, `serializer`)

#### Methods

##### put(key: str, value: Any) -> bool
Store a single key-value pair.

##### get(key: str) -> Optional[Any]
Retrieve a single value by key.

##### collective_put(items: Dict[str, Any]) -> Dict[str, bool]
Store multiple key-value pairs. Returns success status for each key.

##### collective_get(keys: List[str]) -> Dict[str, Optional[Any]]
Retrieve multiple values. Returns dictionary mapping keys to values.

##### collective_delete(keys: List[str]) -> Dict[str, bool]
Delete multiple keys. Returns success status for each key.

##### exists(key: str) -> bool
Check if a key exists in storage.

##### clear() -> bool
Clear all data from storage (collective operation).

##### sync()
Synchronize all processes (MPI barrier).

##### get_info() -> Dict[str, Any]
Get server information (backend type, num processes, rank).

## Running the Examples

### Without MPI (Single Process)

```bash
python distributed_data_server.py
```

### With MPI (Multiple Processes)

```bash
# Run with 4 processes
mpirun -np 4 python test_distributed_data_server.py

# Or with specific hosts
mpirun -np 8 -hostfile myhosts python test_distributed_data_server.py
```

## Advanced Features

### Custom Serialization

For disk-based backends, you can choose between pickle and JSON:

```python
# Using JSON (better for debugging, language interoperability)
server = DistributedDataServer(
    backend_type=StorageBackend.SHARED_DISK,
    num_processes=1,
    process_rank=0,
    base_path="./storage",
    serializer="json"
)

# Using pickle (default, supports more Python objects)
server = DistributedDataServer(
    backend_type=StorageBackend.SHARED_DISK,
    num_processes=1,
    process_rank=0,
    base_path="./storage",
    serializer="pickle"
)
```

### Consistent Hashing (Distributed Disk)

The distributed disk backend uses MD5-based consistent hashing to determine which process stores each key:

```python
owner_rank = hash(key) % num_processes
```

This ensures:
- Deterministic key-to-process mapping
- Load balancing across processes
- Any process can retrieve any key (knows where to look)

### Atomic Writes

Disk-based backends use atomic writes via temporary files:

```python
# Write to temporary file first
temp_file.write(data)
# Then atomically rename
temp_file.rename(final_file)
```

This prevents corruption from concurrent writes or crashes.

## Performance Considerations

1. **Distributed Memory**: Fastest, but limited by RAM and not persistent
2. **Shared Disk**: Good for small-scale parallelism, can bottleneck with many processes
3. **Distributed Disk**: Scales well, balances I/O load across storage devices

## Error Handling

All operations return status indicators:
- `put()` returns `True` on success, `False` on failure
- `get()` returns the value or `None` if not found
- `collective_*()` methods return dictionaries with per-key status

```python
results = server.collective_put(items)
for key, success in results.items():
    if not success:
        print(f"Failed to store {key}")
```

## Testing

Run the comprehensive test suite:

```bash
# Single process
python test_distributed_data_server.py

# Multiple processes with MPI
mpirun -np 4 python test_distributed_data_server.py
```

Tests cover:
- All three backend types
- Collective operations
- Large data objects
- Data consistency
- Concurrent access patterns

## Extending the Framework

To add a new storage backend:

1. Create a class inheriting from `AbstractStorageBackend`
2. Implement all abstract methods: `put()`, `get()`, `delete()`, `exists()`, `clear()`
3. Add backend initialization in `DistributedDataServer.__init__()`

Example:

```python
class RedisBackend(AbstractStorageBackend):
    def __init__(self, redis_host: str, redis_port: int):
        import redis
        self.redis = redis.Redis(host=redis_host, port=redis_port)
    
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        try:
            self.redis.set(key, pickle.dumps(value))
            return True
        except:
            return False
    
    # ... implement other methods
```

## License

This code is provided as-is for educational and research purposes.

## Contributing

Contributions welcome! Areas for enhancement:
- Additional storage backends (Redis, S3, HDF5)
- Async I/O support
- Compression options
- Encryption for sensitive data
- Metadata tracking
- Performance profiling tools
