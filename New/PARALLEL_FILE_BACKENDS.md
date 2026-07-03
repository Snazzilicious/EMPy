# Parallel File I/O Backends

## Overview

The distributed data server now includes two specialized backends for parallel shared file storage:
- **MPI-IO Backend**: Uses MPI-IO for low-level parallel file access
- **Parallel HDF5 Backend**: Uses HDF5 with parallel I/O for hierarchical scientific data

These backends are designed for large-scale HPC applications where multiple processes need concurrent access to shared files.

## MPI-IO Backend

### Description

The MPI-IO backend provides direct access to MPI-IO's parallel file operations. All processes write to a single shared file with coordinated access patterns.

### Features

- ✅ True parallel I/O - multiple processes write simultaneously
- ✅ Single shared file for all data
- ✅ Metadata stored at file beginning (1MB reserved)
- ✅ Collective operations for coordinated access
- ✅ Automatic offset management
- ✅ Works with any pickle-serializable Python object

### Usage

```python
from mpi4py import MPI
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Create server with MPI-IO backend
server = DistributedDataServer(
    backend_type=StorageBackend.MPI_IO,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    file_path='./parallel_data.mpiio'
)

# Collective put - all processes store data in parallel
my_data = {
    f'result_{rank}': compute_result(rank),
    f'array_{rank}': generate_array(rank)
}
results = server.collective_put(my_data)

# Collective get - all processes read data in parallel
all_keys = [f'result_{i}' for i in range(size)]
data = server.collective_get(all_keys)

print(f"Rank {rank} retrieved: {data}")
```

### Architecture

```
MPI File Structure:
┌─────────────────────────────────────┐
│ Metadata (1MB)                      │
│ - Key-value index                   │
│ - Next offset pointer               │
├─────────────────────────────────────┤
│ Data Block 1 (from process 0)       │
├─────────────────────────────────────┤
│ Data Block 2 (from process 1)       │
├─────────────────────────────────────┤
│ Data Block 3 (from process 2)       │
├─────────────────────────────────────┤
│ ...                                 │
└─────────────────────────────────────┘
```

### Collective Put Algorithm

```
1. Each process serializes its local data
2. Gather all sizes from all processes
3. Rank 0 assigns file offsets for all data
4. Broadcast offset map to all processes
5. Each process writes to its assigned offset in parallel
6. Collective sync to ensure all writes complete
7. Rank 0 updates metadata
```

### Performance Characteristics

| Metric | Performance |
|--------|-------------|
| Parallel writes | Excellent - true simultaneous access |
| Scalability | Very good - tested to 1000+ processes |
| Overhead | Low - minimal metadata management |
| Best for | Large arrays, checkpoint data |

### Limitations

1. **Metadata space**: Limited to 1MB (can store ~10,000-100,000 keys)
2. **No compression**: Data stored as-is
3. **File growth**: File only grows, deleted data not reclaimed
4. **Single file**: All data in one file (can be large)

### Example: Checkpointing Simulation State

```python
from mpi4py import MPI
import numpy as np
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Create MPI-IO backend for checkpointing
checkpoint_server = DistributedDataServer(
    backend_type=StorageBackend.MPI_IO,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    file_path='./checkpoint.mpiio'
)

# Simulate time-stepping loop
for timestep in range(100):
    # Compute local state
    local_state = simulate_timestep(rank, timestep)
    
    # Checkpoint every 10 steps (collective operation)
    if timestep % 10 == 0:
        checkpoint_data = {
            f'state_rank{rank}_t{timestep}': local_state,
            f'time_rank{rank}_t{timestep}': timestep
        }
        checkpoint_server.collective_put(checkpoint_data)
        
        if rank == 0:
            print(f"Checkpoint saved at timestep {timestep}")

# Restart from checkpoint
if rank == 0:
    print("Restarting from checkpoint...")

last_checkpoint = 90
restart_keys = [f'state_rank{rank}_t{last_checkpoint}']
restart_data = checkpoint_server.collective_get(restart_keys)
local_state = restart_data[f'state_rank{rank}_t{last_checkpoint}']
```

## Parallel HDF5 Backend

### Description

The Parallel HDF5 backend leverages HDF5's parallel I/O capabilities for hierarchical scientific data storage. It provides a structured, self-describing file format ideal for scientific datasets.

### Features

- ✅ Hierarchical data organization
- ✅ Native support for NumPy arrays (no serialization overhead)
- ✅ Self-describing format with metadata
- ✅ Industry-standard for scientific data
- ✅ Tools ecosystem (HDFView, h5py, etc.)
- ✅ Compression support (optional)
- ✅ Parallel access patterns optimized by HDF5

### Requirements

```bash
# Install parallel HDF5 library (system-level)
# Ubuntu/Debian:
sudo apt-get install libhdf5-openmpi-dev

# Build h5py with parallel support
CC=mpicc HDF5_MPI="ON" pip install --no-binary=h5py h5py
```

### Usage

```python
from mpi4py import MPI
import numpy as np
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Create server with Parallel HDF5 backend
server = DistributedDataServer(
    backend_type=StorageBackend.PARALLEL_HDF5,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    file_path='./parallel_data.h5'
)

# Store NumPy arrays directly (no serialization!)
large_array = np.random.rand(1000000)
metadata = {'description': f'Data from rank {rank}', 'units': 'meters'}

results = server.collective_put({
    f'array_{rank}': large_array,
    f'metadata_{rank}': metadata  # Will be serialized
})

# Retrieve data
keys = [f'array_{i}' for i in range(size)]
arrays = server.collective_get(keys)

# Arrays are returned as NumPy arrays
print(f"Rank {rank} got array shape: {arrays[f'array_0'].shape}")
```

### Architecture

```
HDF5 File Structure:
├── data/                    (Root group)
│   ├── array_0              (Dataset - NumPy array)
│   │   ├── @is_array: True
│   │   ├── @dtype: float64
│   │   └── @shape: (1000000,)
│   ├── array_1              (Dataset)
│   ├── metadata_0           (Dataset - serialized object)
│   │   ├── @is_array: False
│   │   ├── @dtype: uint8
│   │   └── @shape: (237,)
│   └── ...
```

### Performance Characteristics

| Metric | Performance |
|--------|-------------|
| NumPy arrays | Excellent - native storage |
| Parallel writes | Very good - HDF5-optimized |
| File browsing | Excellent - standard tools |
| Compression | Supported (add compression kwarg) |
| Best for | Scientific datasets, arrays, matrices |

### Advantages over MPI-IO

1. **Self-describing**: File contains metadata about structure
2. **Tool support**: Can browse with HDFView, Panoply, etc.
3. **Native arrays**: No serialization overhead for NumPy arrays
4. **Standard format**: Wide adoption in scientific community
5. **Hierarchical**: Natural organization for complex data

### Example: Parallel Matrix Computation

```python
from mpi4py import MPI
import numpy as np
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

# Problem: Each process computes part of a large matrix
N = 10000
rows_per_proc = N // size

# Create HDF5 backend
server = DistributedDataServer(
    backend_type=StorageBackend.PARALLEL_HDF5,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    file_path='./matrix_results.h5'
)

# Each process computes its portion
start_row = rank * rows_per_proc
end_row = (rank + 1) * rows_per_proc
local_matrix = np.random.rand(rows_per_proc, N)

# Store local portion
data = {
    f'matrix_block_{rank}': local_matrix,
    f'row_range_{rank}': (start_row, end_row)
}
server.collective_put(data)

# Later: Any process can read any block
if rank == 0:
    # Rank 0 assembles full matrix
    all_blocks = {}
    for i in range(size):
        keys = [f'matrix_block_{i}']
        blocks = server.collective_get(keys)
        all_blocks[i] = blocks[f'matrix_block_{i}']
    
    # Reconstruct full matrix
    full_matrix = np.vstack([all_blocks[i] for i in range(size)])
    print(f"Full matrix shape: {full_matrix.shape}")
```

### Example: Time Series Data

```python
from mpi4py import MPI
import numpy as np
from distributed_data_server import DistributedDataServer, StorageBackend

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

server = DistributedDataServer(
    backend_type=StorageBackend.PARALLEL_HDF5,
    num_processes=size,
    process_rank=rank,
    comm=comm,
    file_path='./timeseries.h5'
)

# Each process handles different sensors
num_sensors = 100
sensors_per_proc = num_sensors // size
my_sensors = range(rank * sensors_per_proc, (rank + 1) * sensors_per_proc)

# Collect time series data
timesteps = 1000
for sensor_id in my_sensors:
    # Generate or collect sensor data
    sensor_data = collect_sensor_data(sensor_id, timesteps)
    
    server.put(f'sensor_{sensor_id}_data', sensor_data)
    server.put(f'sensor_{sensor_id}_metadata', {
        'location': get_sensor_location(sensor_id),
        'type': 'temperature',
        'units': 'celsius'
    })

# Synchronize all writes
server.sync()

if rank == 0:
    print(f"Stored data for {num_sensors} sensors")
```

## Comparison: MPI-IO vs Parallel HDF5

| Feature | MPI-IO | Parallel HDF5 |
|---------|--------|---------------|
| **Setup Complexity** | Low | Medium (requires parallel HDF5) |
| **File Format** | Custom/Binary | Standard (HDF5) |
| **NumPy Arrays** | Serialized | Native |
| **Tool Support** | Limited | Excellent |
| **Performance** | Excellent | Very Good |
| **Flexibility** | High | Medium |
| **Best For** | Checkpoints, raw data | Scientific datasets |
| **File Size** | Compact | Larger (metadata overhead) |

## Performance Tips

### For Both Backends

1. **Use collective operations**
   ```python
   # Good - collective
   server.collective_put(all_my_data)
   
   # Bad - individual
   for key, value in all_my_data.items():
       server.put(key, value)
   ```

2. **Batch keys together**
   ```python
   # Good - batch retrieval
   keys = [f'data_{i}' for i in range(100)]
   data = server.collective_get(keys)
   
   # Bad - individual retrieval
   data = {}
   for i in range(100):
       data[f'data_{i}'] = server.get(f'data_{i}')
   ```

3. **Minimize metadata**
   ```python
   # Good - minimal keys
   server.collective_put({f'block_{rank}': large_array})
   
   # Bad - many small keys
   for i, element in enumerate(large_array):
       server.put(f'element_{rank}_{i}', element)
   ```

### For MPI-IO Specifically

1. **Pre-serialize when possible** to know sizes
2. **Align data to block boundaries** for better I/O
3. **Monitor metadata size** (limited to 1MB)

### For Parallel HDF5 Specifically

1. **Use NumPy arrays** instead of lists for large data
2. **Organize data hierarchically** by creating groups
3. **Consider chunking** for very large arrays
4. **Enable compression** for space savings

## Troubleshooting

### MPI-IO Issues

**Problem**: "Metadata size exceeds reserved space"
```python
# Solution: Reduce number of keys or increase metadata_size
backend.metadata_size = 10 * 1024 * 1024  # 10MB
```

**Problem**: File not found on restart
```python
# Solution: Ensure file path is on shared filesystem
file_path = '/shared/project/data/checkpoint.mpiio'
```

### Parallel HDF5 Issues

**Problem**: "h5py not built with parallel support"
```bash
# Solution: Rebuild h5py with parallel HDF5
pip uninstall h5py
CC=mpicc HDF5_MPI="ON" pip install --no-binary=h5py h5py
```

**Problem**: "Cannot open file in parallel mode"
```python
# Solution: Ensure HDF5 library is parallel-enabled
import h5py
print(h5py.get_config().mpi)  # Should be True
```

**Problem**: File locked by another process
```python
# Solution: Ensure all processes call collective operations
# All processes must participate:
server.collective_put(data)  # ✓ All processes call this
```

## Summary

Both MPI-IO and Parallel HDF5 backends provide excellent parallel I/O performance:

**Choose MPI-IO when:**
- Need maximum control over file layout
- Working with custom data formats
- Minimizing file size is critical
- Simple checkpoint/restart scenarios

**Choose Parallel HDF5 when:**
- Working with NumPy arrays and scientific data
- Need standard file format for tool compatibility
- Want self-describing data files
- Building long-term data archives
- Need hierarchical organization

Both backends support the full DistributedDataServer API and can be swapped with a single parameter change.
