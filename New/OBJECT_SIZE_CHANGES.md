# Object Size Changes - Design Analysis

## Question
Do the backends support changing the size of an object that has been stored (i.e., updating a key with a different-sized value)?

## Summary

| Backend | Size Change Support | Notes |
|---------|-------------------|-------|
| Distributed Memory | ✅ Full | No limitations |
| Shared Disk | ✅ Full | Old file replaced |
| Distributed Disk | ✅ Full | Old file replaced |
| MPI-IO | ⚠️ Partial | Creates dead space |
| Parallel HDF5 | ✅ Good | May fragment over time |

## Detailed Analysis

### 1. Distributed Memory Backend

**Support: ✅ Full**

```python
# Example
server.put("data", [1, 2, 3])        # Store small list
server.put("data", [1, 2, 3, 4, 5])  # Update with larger list - works fine
```

**How it works:**
- Data stored in Python dictionary: `self.local_storage[key] = value`
- Python dictionaries handle any size change automatically
- No memory fragmentation issues
- Old value garbage collected

**Limitations:** None

### 2. Shared Disk Backend

**Support: ✅ Full**

```python
# Example
server.put("result", small_array)   # 1KB file
server.put("result", large_array)   # 10KB file - works fine
```

**How it works:**
```python
def put(self, key, value, process_rank):
    file_path = self._get_file_path(key)
    serialized_data = self._serialize(value)
    
    # Write to temporary file
    temp_path = file_path.with_suffix('.tmp')
    with open(temp_path, 'wb') as f:
        f.write(serialized_data)  # Any size
    
    # Replace old file (atomic operation)
    temp_path.replace(file_path)  # Old file deleted
```

**Key points:**
- Each key gets its own file
- Update creates new temp file of any size
- Old file completely replaced
- No disk space wasted

**Limitations:** None

### 3. Distributed Disk Backend

**Support: ✅ Full**

Same implementation as Shared Disk Backend. Each key maps to its own file in a process-specific directory, so size changes are fully supported.

### 4. MPI-IO Backend

**Support: ⚠️ Partial (with limitations)**

```python
# Example
server.put("checkpoint", small_state)   # Stores at offset 1MB, size 100KB
server.put("checkpoint", large_state)   # Stores at offset 1.1MB, size 500KB
# Old 100KB space is now dead space - never reclaimed!
```

**Current Implementation:**

```python
def put(self, key, value, process_rank):
    serialized = pickle.dumps(value)
    size = len(serialized)
    
    if self.rank == 0:
        offset = self.next_offset  # Always allocates new space
        self.metadata[key] = (offset, size)
        self.next_offset += size  # File grows
    
    # Write to new location
    self.mpi_file.Seek(offset)
    self.mpi_file.Write(serialized)
```

**Problems:**
1. **Dead Space**: Old space not reused or reclaimed
2. **File Growth**: File only grows, never shrinks
3. **Fragmentation**: Repeated updates cause significant waste

**Example of fragmentation:**
```
Initial:
[Metadata 1MB][Data_A: 100KB]

After updating with larger value:
[Metadata 1MB][Data_A_old: 100KB (dead)][Data_A_new: 500KB]

After multiple updates:
[Metadata 1MB][Dead: 100KB][Dead: 500KB][Dead: 200KB][Data_A_current: 1MB]
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                        Wasted space!
```

**Workarounds:**

1. **Don't update, use new keys:**
   ```python
   # Instead of updating
   server.put("state", new_state)  # BAD
   
   # Use versioned keys
   server.put(f"state_v{version}", new_state)  # GOOD
   ```

2. **Periodic compaction** (requires implementation):
   ```python
   def compact(self):
       """Rebuild file without dead space."""
       # Read all current data
       all_data = {}
       for key, (offset, size) in self.metadata.items():
           all_data[key] = self.get(key, self.rank)
       
       # Close old file
       self.mpi_file.Close()
       
       # Create new file and rewrite all data
       # ... (implementation needed)
   ```

3. **Use other backends for frequently-updated data:**
   ```python
   # MPI-IO for write-once checkpoint data
   checkpoint_server = DistributedDataServer(
       backend_type=StorageBackend.MPI_IO, ...
   )
   
   # HDF5 for frequently-updated results
   results_server = DistributedDataServer(
       backend_type=StorageBackend.PARALLEL_HDF5, ...
   )
   ```

### 5. Parallel HDF5 Backend

**Support: ✅ Good (with minor caveats)**

```python
# Example
server.put("matrix", small_matrix)  # Creates dataset
server.put("matrix", large_matrix)  # Deletes old, creates new - works fine
```

**How it works:**
```python
def put(self, key, value, process_rank):
    dataset_name = self._get_dataset_name(key)
    
    # Delete existing dataset if present
    if dataset_name in self.h5file:
        del self.h5file[dataset_name]  # HDF5 marks space as free
    
    # Create new dataset (any size)
    dset = self.h5file.create_dataset(dataset_name, data=data)
```

**Key points:**
- HDF5 internally manages space allocation
- Deleted datasets free their space
- HDF5 can reuse freed space for new datasets
- File may still grow over time with many updates

**Potential issues:**
1. **Fragmentation**: Repeated updates can fragment HDF5 file
2. **File size**: May not shrink even after deletions

**Mitigation:**
```python
# Periodic repacking (external tool)
# After many updates, compact the HDF5 file
import subprocess
subprocess.run(['h5repack', '-i', 'data.h5', '-o', 'data_compact.h5'])
```

Or use HDF5 Python API:
```python
import h5py

def repack_hdf5(old_file, new_file, comm):
    """Repack HDF5 file to reclaim space."""
    # Read all data from old file
    old_h5 = h5py.File(old_file, 'r', driver='mpio', comm=comm)
    all_data = {}
    for key in old_h5['data'].keys():
        all_data[key] = old_h5[f'data/{key}'][:]
    old_h5.close()
    
    # Write to new compact file
    new_h5 = h5py.File(new_file, 'w', driver='mpio', comm=comm)
    new_h5.create_group('data')
    for key, data in all_data.items():
        new_h5.create_dataset(f'data/{key}', data=data)
    new_h5.close()
```

## Recommendations

### For Frequently Updated Data

1. **Best choice: Distributed Memory**
   - No size change overhead
   - No disk space issues
   - Limited by RAM only

2. **Second best: Shared/Distributed Disk**
   - Clean file replacement
   - No wasted space
   - Works for any size

3. **Use with caution: Parallel HDF5**
   - Good support, but periodic repacking needed
   - Best for mostly-static data with occasional updates

4. **Avoid: MPI-IO**
   - Significant space waste on updates
   - Better for write-once scenarios
   - Use versioned keys if updates needed

### For Write-Once Data

All backends work well when data is written once and not updated:
- MPI-IO: Excellent (no dead space issue)
- Parallel HDF5: Excellent (no fragmentation)
- Others: Also excellent

## Design Improvements

To better support size changes, especially for MPI-IO, we could add:

### 1. Free Space Tracking

```python
class MPIIOBackend:
    def __init__(self, ...):
        self.metadata = {}
        self.free_spaces = []  # Track (offset, size) of freed space
        
    def put(self, key, value, process_rank):
        serialized = pickle.dumps(value)
        size = len(serialized)
        
        # Check if key exists (will be updated)
        if key in self.metadata:
            old_offset, old_size = self.metadata[key]
            self.free_spaces.append((old_offset, old_size))
        
        # Try to find free space that fits
        offset = self._find_free_space(size)
        if offset is None:
            # Allocate new space at end
            offset = self.next_offset
            self.next_offset += size
        
        self.metadata[key] = (offset, size)
        # ... write data ...
    
    def _find_free_space(self, needed_size):
        """Find free space block that can fit needed_size."""
        for i, (offset, size) in enumerate(self.free_spaces):
            if size >= needed_size:
                # Use this space
                self.free_spaces.pop(i)
                # If space is larger, add remainder back
                if size > needed_size:
                    self.free_spaces.append((offset + needed_size, size - needed_size))
                return offset
        return None
```

### 2. Compaction Method

```python
def compact(self):
    """
    Compact the MPI-IO file to remove dead space.
    Collective operation - all processes must call.
    """
    if self.rank == 0:
        print("Compacting MPI-IO file...")
    
    # Read all current data
    all_keys = list(self.metadata.keys())
    all_data = {}
    
    for key in all_keys:
        all_data[key] = self.get(key, self.rank)
    
    # Close and reopen file in write mode
    self.mpi_file.Close()
    from mpi4py import MPI
    self.mpi_file = MPI.File.Open(self.comm, self.file_path, 
                                    MPI.MODE_CREATE | MPI.MODE_WRONLY)
    
    # Reset metadata
    if self.rank == 0:
        self.metadata = {}
        self.next_offset = self.metadata_size
    
    # Rewrite all data compactly
    self.collective_put(all_data, self.rank)
    
    if self.rank == 0:
        print(f"Compaction complete. File compacted from old size to new size.")
```

### 3. Update-Friendly API

```python
def put_or_update(self, key, value, allow_growth=False):
    """
    Put operation that handles size changes intelligently.
    
    Args:
        key: Key to store
        value: Value to store
        allow_growth: If False and value is larger, raise error
    """
    serialized = pickle.dumps(value)
    new_size = len(serialized)
    
    if key in self.metadata:
        old_offset, old_size = self.metadata[key]
        
        if new_size <= old_size:
            # Fits in old space - just overwrite
            self.mpi_file.Seek(old_offset)
            self.mpi_file.Write(serialized)
            self.metadata[key] = (old_offset, new_size)
            return True
        
        elif allow_growth:
            # Need more space - allocate new
            return self.put(key, value, self.rank)
        
        else:
            raise ValueError(f"New value too large ({new_size} > {old_size}). "
                           f"Set allow_growth=True or use a versioned key.")
    else:
        return self.put(key, value, self.rank)
```

## Conclusion

**Current State:**
- Memory and disk backends: ✅ Fully support size changes
- MPI-IO backend: ⚠️ Works but wastes space
- HDF5 backend: ✅ Good support with minor fragmentation

**Best Practices:**
1. Use versioned keys for MPI-IO: `f"state_v{version}"` instead of `"state"`
2. Periodic compaction for frequently-updated MPI-IO files
3. HDF5 repacking for long-running applications
4. Choose appropriate backend based on update patterns
5. Document size change behavior in application code

**Future Enhancements:**
- Add free space tracking to MPI-IO backend
- Implement automatic compaction triggers
- Add size-change warnings to API
- Provide `put_or_update()` method with explicit size checks
