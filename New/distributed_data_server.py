"""
Distributed Data Server Class

A generic distributed data server that supports collective get/put operations
for multiple objects. The storage backend can be distributed memory, shared disk,
or distributed disk.

Author: Generated for distributed computing applications
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple, Optional, Union
import pickle
import json
import os
from pathlib import Path
from enum import Enum
import hashlib


class StorageBackend(Enum):
    """Enumeration of supported storage backends."""
    DISTRIBUTED_MEMORY = "distributed_memory"
    SHARED_DISK = "shared_disk"
    DISTRIBUTED_DISK = "distributed_disk"
    MPI_IO = "mpi_io"
    PARALLEL_HDF5 = "parallel_hdf5"


class AbstractStorageBackend(ABC):
    """Abstract base class for storage backends."""
    
    @abstractmethod
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """
        Store a single key-value pair.
        
        Args:
            key: Unique identifier for the data
            value: Data to store
            process_rank: Rank of the process storing the data
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """
        Retrieve a single value by key.
        
        Args:
            key: Unique identifier for the data
            process_rank: Rank of the process retrieving the data
            
        Returns:
            The stored value, or None if not found
        """
        pass
    
    @abstractmethod
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective operation to store multiple key-value pairs.
        This is a collective operation that must be called by all processes.
        
        Args:
            items: Dictionary of key-value pairs to store
            process_rank: Rank of the process
            
        Returns:
            Dictionary mapping keys to success status
        """
        pass
    
    @abstractmethod
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective operation to retrieve multiple values.
        This is a collective operation that must be called by all processes.
        
        Args:
            keys: List of keys to retrieve
            process_rank: Rank of the process
            
        Returns:
            Dictionary mapping keys to their values (or None if not found)
        """
        pass
    
    @abstractmethod
    def delete(self, key: str, process_rank: int) -> bool:
        """
        Delete a single key-value pair.
        
        Args:
            key: Unique identifier for the data
            process_rank: Rank of the process deleting the data
            
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def exists(self, key: str) -> bool:
        """
        Check if a key exists in storage.
        
        Args:
            key: Unique identifier to check
            
        Returns:
            True if key exists, False otherwise
        """
        pass
    
    @abstractmethod
    def clear(self) -> bool:
        """
        Clear all data from storage.
        
        Returns:
            True if successful, False otherwise
        """
        pass
    
    @abstractmethod
    def sync(self):
        """
        Synchronize all pending operations.
        Ensures all I/O requests are completed.
        """
        pass


class DistributedMemoryBackend(AbstractStorageBackend):
    """
    Storage backend using distributed memory with cross-process communication.
    Each process maintains its own local storage, but can access data from
    other processes via MPI communication. Keys are distributed across processes
    using consistent hashing.
    """
    
    def __init__(self, comm=None, num_processes: int = 1):
        """
        Initialize distributed memory backend.
        
        Args:
            comm: MPI communicator (required for cross-process access)
            num_processes: Total number of processes
        """
        self.local_storage: Dict[str, Any] = {}
        self.comm = comm
        self.num_processes = num_processes
        self.rank = comm.Get_rank() if comm is not None else 0
        
    def _get_owner_rank(self, key: str) -> int:
        """Determine which process owns a given key using consistent hashing."""
        key_hash = int(hashlib.md5(key.encode()).hexdigest(), 16)
        return key_hash % self.num_processes
    
    def _mpi_put(self, key: str, value: Any, target_rank: int) -> bool:
        """Send data to another process via MPI."""
        if self.comm is None:
            return False
        
        try:
            # Send put request
            request_data = {'operation': 'put', 'key': key, 'value': value}
            self.comm.send(request_data, dest=target_rank, tag=1)
            # Receive acknowledgment
            ack = self.comm.recv(source=target_rank, tag=2)
            return ack
        except Exception as e:
            print(f"[Rank {self.rank}] Error in MPI put: {e}")
            return False
    
    def _mpi_get(self, key: str, target_rank: int) -> Optional[Any]:
        """Request data from another process via MPI."""
        if self.comm is None:
            return None
        
        try:
            # Send get request
            request_data = {'operation': 'get', 'key': key}
            self.comm.send(request_data, dest=target_rank, tag=1)
            # Receive response
            response = self.comm.recv(source=target_rank, tag=3)
            return response
        except Exception as e:
            print(f"[Rank {self.rank}] Error in MPI get: {e}")
            return None
    
    def _mpi_delete(self, key: str, target_rank: int) -> bool:
        """Delete data on another process via MPI."""
        if self.comm is None:
            return False
        
        try:
            # Send delete request
            request_data = {'operation': 'delete', 'key': key}
            self.comm.send(request_data, dest=target_rank, tag=1)
            # Receive acknowledgment
            ack = self.comm.recv(source=target_rank, tag=2)
            return ack
        except Exception as e:
            print(f"[Rank {self.rank}] Error in MPI delete: {e}")
            return False
    
    def process_requests(self):
        """
        Process incoming MPI requests from other processes.
        This should be called periodically or in a separate thread.
        Non-blocking check for incoming messages.
        """
        if self.comm is None:
            return
        
        # Check for incoming requests (non-blocking)
        status = self.comm.iprobe(source=self.comm.ANY_SOURCE, tag=1)
        
        while status:
            # Receive the request
            source = status.source
            request = self.comm.recv(source=source, tag=1)
            
            if request['operation'] == 'put':
                # Store data locally
                key = request['key']
                value = request['value']
                try:
                    self.local_storage[key] = value
                    self.comm.send(True, dest=source, tag=2)
                except Exception as e:
                    print(f"[Rank {self.rank}] Error processing put: {e}")
                    self.comm.send(False, dest=source, tag=2)
            
            elif request['operation'] == 'get':
                # Retrieve data locally
                key = request['key']
                value = self.local_storage.get(key, None)
                self.comm.send(value, dest=source, tag=3)
            
            elif request['operation'] == 'delete':
                # Delete data locally
                key = request['key']
                try:
                    if key in self.local_storage:
                        del self.local_storage[key]
                        self.comm.send(True, dest=source, tag=2)
                    else:
                        self.comm.send(False, dest=source, tag=2)
                except Exception as e:
                    print(f"[Rank {self.rank}] Error processing delete: {e}")
                    self.comm.send(False, dest=source, tag=2)
            
            # Check for more requests
            status = self.comm.iprobe(source=self.comm.ANY_SOURCE, tag=1)
        
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """
        Store data in distributed memory.
        Data is sent to the owning process based on consistent hashing.
        """
        owner_rank = self._get_owner_rank(key)
        
        if owner_rank == self.rank:
            # Local storage
            try:
                self.local_storage[key] = value
                return True
            except Exception as e:
                print(f"[Rank {self.rank}] Error storing key {key}: {e}")
                return False
        else:
            # Remote storage via MPI
            if self.comm is not None:
                return self._mpi_put(key, value, owner_rank)
            else:
                print(f"[Rank {self.rank}] Cannot store remotely without MPI")
                return False
    
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """
        Retrieve data from distributed memory.
        Data is requested from the owning process based on consistent hashing.
        """
        owner_rank = self._get_owner_rank(key)
        
        if owner_rank == self.rank:
            # Local retrieval
            return self.local_storage.get(key, None)
        else:
            # Remote retrieval via MPI
            if self.comm is not None:
                return self._mpi_get(key, owner_rank)
            else:
                print(f"[Rank {self.rank}] Cannot retrieve remotely without MPI")
                return None
    
    def delete(self, key: str, process_rank: int) -> bool:
        """
        Delete data from distributed memory.
        Data is deleted on the owning process based on consistent hashing.
        """
        owner_rank = self._get_owner_rank(key)
        
        if owner_rank == self.rank:
            # Local deletion
            try:
                if key in self.local_storage:
                    del self.local_storage[key]
                    return True
                return False
            except Exception as e:
                print(f"[Rank {self.rank}] Error deleting key {key}: {e}")
                return False
        else:
            # Remote deletion via MPI
            if self.comm is not None:
                return self._mpi_delete(key, owner_rank)
            else:
                print(f"[Rank {self.rank}] Cannot delete remotely without MPI")
                return False
    
    def exists(self, key: str) -> bool:
        """
        Check if key exists in distributed memory.
        Queries the owning process based on consistent hashing.
        """
        owner_rank = self._get_owner_rank(key)
        
        if owner_rank == self.rank:
            # Local check
            return key in self.local_storage
        else:
            # Remote check via get (if None returned, key doesn't exist)
            if self.comm is not None:
                value = self._mpi_get(key, owner_rank)
                return value is not None
            else:
                return False
    
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective put operation for distributed memory.
        All processes must call this method. Ensures all I/O requests complete
        before returning.
        """
        results = {}
        
        # Each process puts its items
        for key, value in items.items():
            success = self.put(key, value, process_rank)
            results[key] = success
        
        # Process any pending requests from other processes
        # This is critical for collective operations
        if self.comm is not None:
            # Allow all processes to complete their puts and process incoming requests
            self.comm.barrier()
            self.process_requests()
            self.comm.barrier()
        
        return results
    
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective get operation for distributed memory.
        All processes must call this method. Ensures all I/O requests complete
        before returning.
        """
        results = {}
        
        # Each process gets its requested keys
        for key in keys:
            value = self.get(key, process_rank)
            results[key] = value
        
        # Process any pending requests from other processes
        if self.comm is not None:
            # Allow all processes to complete their gets and process incoming requests
            self.comm.barrier()
            self.process_requests()
            self.comm.barrier()
        
        return results
    
    def clear(self) -> bool:
        """Clear all local memory storage on this process."""
        try:
            self.local_storage.clear()
            return True
        except Exception as e:
            print(f"[Rank {self.rank}] Error clearing storage: {e}")
            return False
    
    def sync(self):
        """
        Synchronize all processes and complete pending I/O requests.
        """
        if self.comm is not None:
            self.comm.barrier()
            self.process_requests()
            self.comm.barrier()


class SharedDiskBackend(AbstractStorageBackend):
    """
    Storage backend using a shared disk accessible by all processes.
    All processes read/write to the same directory.
    """
    
    def __init__(self, base_path: str, serializer: str = "pickle"):
        """
        Initialize shared disk backend.
        
        Args:
            base_path: Base directory for shared storage
            serializer: Serialization method ("pickle" or "json")
        """
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.serializer = serializer
        
    def _get_file_path(self, key: str) -> Path:
        """Generate file path for a given key."""
        # Hash the key to create a safe filename
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.base_path / f"{key_hash}.dat"
    
    def _serialize(self, value: Any) -> bytes:
        """Serialize value for storage."""
        if self.serializer == "pickle":
            return pickle.dumps(value)
        elif self.serializer == "json":
            return json.dumps(value).encode('utf-8')
        else:
            raise ValueError(f"Unknown serializer: {self.serializer}")
    
    def _deserialize(self, data: bytes) -> Any:
        """Deserialize value from storage."""
        if self.serializer == "pickle":
            return pickle.loads(data)
        elif self.serializer == "json":
            return json.loads(data.decode('utf-8'))
        else:
            raise ValueError(f"Unknown serializer: {self.serializer}")
    
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """Store data to shared disk."""
        try:
            file_path = self._get_file_path(key)
            serialized_data = self._serialize(value)
            
            # Write atomically using temporary file
            temp_path = file_path.with_suffix('.tmp')
            with open(temp_path, 'wb') as f:
                f.write(serialized_data)
            temp_path.replace(file_path)
            return True
        except Exception as e:
            print(f"Error storing key {key}: {e}")
            return False
    
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """Retrieve data from shared disk."""
        try:
            file_path = self._get_file_path(key)
            if not file_path.exists():
                return None
            
            with open(file_path, 'rb') as f:
                data = f.read()
            return self._deserialize(data)
        except Exception as e:
            print(f"Error retrieving key {key}: {e}")
            return None
    
    def delete(self, key: str, process_rank: int) -> bool:
        """Delete data from shared disk."""
        try:
            file_path = self._get_file_path(key)
            if file_path.exists():
                file_path.unlink()
                return True
            return False
        except Exception as e:
            print(f"Error deleting key {key}: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists on shared disk."""
        file_path = self._get_file_path(key)
        return file_path.exists()
    
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective put operation for shared disk.
        All processes must call this method. Ensures all file writes complete
        before returning.
        """
        results = {}
        
        # Each process writes its items
        for key, value in items.items():
            success = self.put(key, value, process_rank)
            results[key] = success
        
        # OS-level file sync to ensure data is flushed to disk
        try:
            os.sync()
        except:
            pass  # Not all systems support os.sync()
        
        return results
    
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective get operation for shared disk.
        All processes must call this method. Ensures all file reads complete
        before returning.
        """
        results = {}
        
        # Each process reads its requested keys
        for key in keys:
            value = self.get(key, process_rank)
            results[key] = value
        
        return results
    
    def clear(self) -> bool:
        """Clear all files from shared disk storage."""
        try:
            for file_path in self.base_path.glob("*.dat"):
                file_path.unlink()
            return True
        except Exception as e:
            print(f"Error clearing storage: {e}")
            return False
    
    def sync(self):
        """
        Synchronize all pending disk operations.
        Ensures all writes are flushed to persistent storage.
        """
        try:
            os.sync()
        except:
            pass  # Not all systems support os.sync()


class DistributedDiskBackend(AbstractStorageBackend):
    """
    Storage backend using distributed disk where each process has its own
    storage directory. Data is partitioned across processes.
    """
    
    def __init__(self, base_path: str, num_processes: int, serializer: str = "pickle"):
        """
        Initialize distributed disk backend.
        
        Args:
            base_path: Base directory for distributed storage
            num_processes: Total number of processes
            serializer: Serialization method ("pickle" or "json")
        """
        self.base_path = Path(base_path)
        self.num_processes = num_processes
        self.serializer = serializer
        
        # Create directories for each process
        for rank in range(num_processes):
            rank_dir = self.base_path / f"rank_{rank}"
            rank_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_owner_rank(self, key: str) -> int:
        """Determine which process owns a given key using consistent hashing."""
        key_hash = int(hashlib.md5(key.encode()).hexdigest(), 16)
        return key_hash % self.num_processes
    
    def _get_file_path(self, key: str, owner_rank: int) -> Path:
        """Generate file path for a given key on the owner's disk."""
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.base_path / f"rank_{owner_rank}" / f"{key_hash}.dat"
    
    def _serialize(self, value: Any) -> bytes:
        """Serialize value for storage."""
        if self.serializer == "pickle":
            return pickle.dumps(value)
        elif self.serializer == "json":
            return json.dumps(value).encode('utf-8')
        else:
            raise ValueError(f"Unknown serializer: {self.serializer}")
    
    def _deserialize(self, data: bytes) -> Any:
        """Deserialize value from storage."""
        if self.serializer == "pickle":
            return pickle.loads(data)
        elif self.serializer == "json":
            return json.loads(data.decode('utf-8'))
        else:
            raise ValueError(f"Unknown serializer: {self.serializer}")
    
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """Store data to the appropriate distributed disk."""
        try:
            owner_rank = self._get_owner_rank(key)
            file_path = self._get_file_path(key, owner_rank)
            serialized_data = self._serialize(value)
            
            # Write atomically using temporary file
            temp_path = file_path.with_suffix('.tmp')
            with open(temp_path, 'wb') as f:
                f.write(serialized_data)
            temp_path.replace(file_path)
            return True
        except Exception as e:
            print(f"Error storing key {key}: {e}")
            return False
    
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """Retrieve data from the appropriate distributed disk."""
        try:
            owner_rank = self._get_owner_rank(key)
            file_path = self._get_file_path(key, owner_rank)
            
            if not file_path.exists():
                return None
            
            with open(file_path, 'rb') as f:
                data = f.read()
            return self._deserialize(data)
        except Exception as e:
            print(f"Error retrieving key {key}: {e}")
            return None
    
    def delete(self, key: str, process_rank: int) -> bool:
        """Delete data from the appropriate distributed disk."""
        try:
            owner_rank = self._get_owner_rank(key)
            file_path = self._get_file_path(key, owner_rank)
            
            if file_path.exists():
                file_path.unlink()
                return True
            return False
        except Exception as e:
            print(f"Error deleting key {key}: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists on distributed disk."""
        owner_rank = self._get_owner_rank(key)
        file_path = self._get_file_path(key, owner_rank)
        return file_path.exists()
    
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective put operation for distributed disk.
        All processes must call this method. Ensures all file writes complete
        before returning.
        """
        results = {}
        
        # Each process writes its items (distributed via consistent hashing)
        for key, value in items.items():
            success = self.put(key, value, process_rank)
            results[key] = success
        
        # OS-level file sync to ensure data is flushed to disk
        try:
            os.sync()
        except:
            pass  # Not all systems support os.sync()
        
        return results
    
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective get operation for distributed disk.
        All processes must call this method. Ensures all file reads complete
        before returning.
        """
        results = {}
        
        # Each process reads its requested keys (from appropriate disk locations)
        for key in keys:
            value = self.get(key, process_rank)
            results[key] = value
        
        return results
    
    def clear(self) -> bool:
        """Clear all files from distributed disk storage."""
        try:
            for rank in range(self.num_processes):
                rank_dir = self.base_path / f"rank_{rank}"
                for file_path in rank_dir.glob("*.dat"):
                    file_path.unlink()
            return True
        except Exception as e:
            print(f"Error clearing storage: {e}")
            return False
    
    def sync(self):
        """
        Synchronize all pending disk operations.
        Ensures all writes are flushed to persistent storage.
        """
        try:
            os.sync()
        except:
            pass  # Not all systems support os.sync()


class MPIIOBackend(AbstractStorageBackend):
    """
    Storage backend using MPI-IO for parallel file I/O.
    All processes write to a single shared file using MPI collective I/O operations.
    Excellent for large-scale parallel applications with very large data.
    """
    
    def __init__(self, file_path: str, comm, mode='r+'):
        """
        Initialize MPI-IO backend.
        
        Args:
            file_path: Path to the shared MPI file
            comm: MPI communicator (required)
            mode: File access mode ('r', 'w', 'r+')
        """
        if comm is None:
            raise ValueError("MPI-IO backend requires an MPI communicator")
        
        self.file_path = file_path
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.mode = mode
        
        # Metadata: key -> (offset, size) mapping
        # Stored at the beginning of the file
        self.metadata: Dict[str, Tuple[int, int]] = {}
        self.metadata_size = 1024 * 1024  # 1MB reserved for metadata
        self.next_offset = self.metadata_size
        
        # Open or create the MPI file
        from mpi4py import MPI
        self.amode = MPI.MODE_CREATE | MPI.MODE_RDWR
        
        try:
            self.mpi_file = MPI.File.Open(comm, file_path, self.amode)
            self._load_metadata()
        except Exception as e:
            print(f"[Rank {self.rank}] Error opening MPI file: {e}")
            self.mpi_file = None
    
    def _load_metadata(self):
        """Load metadata from the file (collective operation)."""
        if self.mpi_file is None:
            return
        
        try:
            # Only rank 0 reads metadata
            if self.rank == 0:
                self.mpi_file.Seek(0)
                meta_bytes = bytearray(self.metadata_size)
                self.mpi_file.Read(meta_bytes)
                
                # Try to unpickle metadata
                try:
                    meta_data = pickle.loads(bytes(meta_bytes).rstrip(b'\x00'))
                    self.metadata = meta_data.get('keys', {})
                    self.next_offset = meta_data.get('next_offset', self.metadata_size)
                except:
                    # New file, no metadata yet
                    self.metadata = {}
                    self.next_offset = self.metadata_size
            
            # Broadcast metadata to all processes
            self.metadata = self.comm.bcast(self.metadata, root=0)
            self.next_offset = self.comm.bcast(self.next_offset, root=0)
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error loading metadata: {e}")
            self.metadata = {}
            self.next_offset = self.metadata_size
    
    def _save_metadata(self):
        """Save metadata to the file (collective operation)."""
        if self.mpi_file is None:
            return
        
        try:
            # Only rank 0 writes metadata
            if self.rank == 0:
                meta_data = {
                    'keys': self.metadata,
                    'next_offset': self.next_offset
                }
                meta_bytes = pickle.dumps(meta_data)
                
                if len(meta_bytes) > self.metadata_size:
                    print(f"[Rank 0] Warning: Metadata size ({len(meta_bytes)}) exceeds reserved space")
                
                # Pad to metadata_size
                meta_bytes = meta_bytes.ljust(self.metadata_size, b'\x00')
                
                self.mpi_file.Seek(0)
                self.mpi_file.Write(meta_bytes[:self.metadata_size])
            
            # Barrier to ensure metadata is written
            self.comm.barrier()
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error saving metadata: {e}")
    
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """Store data using MPI-IO (not truly parallel, use collective_put instead)."""
        if self.mpi_file is None:
            return False
        
        try:
            # Serialize the value
            serialized = pickle.dumps(value)
            size = len(serialized)
            
            # Allocate space (collective decision on rank 0)
            offset = None
            if self.rank == 0:
                offset = self.next_offset
                self.metadata[key] = (offset, size)
                self.next_offset += size
            
            # Broadcast offset to all ranks
            offset = self.comm.bcast(offset, root=0)
            self.metadata = self.comm.bcast(self.metadata, root=0)
            self.next_offset = self.comm.bcast(self.next_offset, root=0)
            
            # Only the calling process writes
            if process_rank == self.rank:
                self.mpi_file.Seek(offset)
                self.mpi_file.Write(serialized)
            
            self.comm.barrier()
            return True
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in MPI-IO put: {e}")
            return False
    
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """Retrieve data using MPI-IO."""
        if self.mpi_file is None or key not in self.metadata:
            return None
        
        try:
            offset, size = self.metadata[key]
            
            # Read data
            self.mpi_file.Seek(offset)
            data = bytearray(size)
            self.mpi_file.Read(data)
            
            # Deserialize
            return pickle.loads(bytes(data))
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in MPI-IO get: {e}")
            return None
    
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective put using MPI-IO.
        All processes must call this. Each process's data is written in parallel.
        """
        if self.mpi_file is None:
            return {key: False for key in items}
        
        results = {}
        
        try:
            # Gather all items from all processes to determine offsets
            all_items = self.comm.allgather(list(items.keys()))
            
            # Serialize local data
            local_data = {}
            for key, value in items.items():
                local_data[key] = pickle.dumps(value)
            
            # Rank 0 assigns offsets for all data
            offset_map = {}
            if self.rank == 0:
                current_offset = self.next_offset
                for rank_idx, rank_keys in enumerate(all_items):
                    for key in rank_keys:
                        # We don't know size yet, will gather it
                        offset_map[key] = None
            
            # Gather sizes
            local_sizes = {key: len(data) for key, data in local_data.items()}
            all_sizes = self.comm.allgather(local_sizes)
            
            # Rank 0 assigns offsets with known sizes
            if self.rank == 0:
                current_offset = self.next_offset
                for rank_idx, rank_sizes in enumerate(all_sizes):
                    for key, size in rank_sizes.items():
                        offset_map[key] = current_offset
                        self.metadata[key] = (current_offset, size)
                        current_offset += size
                self.next_offset = current_offset
            
            # Broadcast offset map and metadata
            offset_map = self.comm.bcast(offset_map, root=0)
            self.metadata = self.comm.bcast(self.metadata, root=0)
            self.next_offset = self.comm.bcast(self.next_offset, root=0)
            
            # Each process writes its data in parallel
            for key, data in local_data.items():
                offset = offset_map[key]
                self.mpi_file.Seek(offset)
                self.mpi_file.Write(data)
                results[key] = True
            
            # Collective sync
            self.mpi_file.Sync()
            self.comm.barrier()
            
            # Save metadata
            self._save_metadata()
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in collective put: {e}")
            for key in items:
                results[key] = False
        
        return results
    
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective get using MPI-IO.
        All processes must call this. Each process can read different keys in parallel.
        """
        results = {}
        
        try:
            # Each process reads its requested keys
            for key in keys:
                if key in self.metadata:
                    offset, size = self.metadata[key]
                    self.mpi_file.Seek(offset)
                    data = bytearray(size)
                    self.mpi_file.Read(data)
                    results[key] = pickle.loads(bytes(data))
                else:
                    results[key] = None
            
            # Barrier to ensure all reads complete
            self.comm.barrier()
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in collective get: {e}")
            for key in keys:
                results[key] = None
        
        return results
    
    def delete(self, key: str, process_rank: int) -> bool:
        """Delete a key (marks as deleted in metadata)."""
        try:
            if self.rank == 0:
                if key in self.metadata:
                    del self.metadata[key]
                    self._save_metadata()
                    success = True
                else:
                    success = False
            else:
                success = None
            
            success = self.comm.bcast(success, root=0)
            self.metadata = self.comm.bcast(self.metadata, root=0)
            
            return success
        except Exception as e:
            print(f"[Rank {self.rank}] Error in delete: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if key exists."""
        return key in self.metadata
    
    def clear(self) -> bool:
        """Clear all data (resets file)."""
        try:
            if self.rank == 0:
                self.metadata = {}
                self.next_offset = self.metadata_size
                self._save_metadata()
            
            self.comm.barrier()
            self.metadata = self.comm.bcast(self.metadata, root=0)
            self.next_offset = self.comm.bcast(self.next_offset, root=0)
            
            return True
        except Exception as e:
            print(f"[Rank {self.rank}] Error clearing: {e}")
            return False
    
    def sync(self):
        """Synchronize file to disk."""
        if self.mpi_file is not None:
            self.mpi_file.Sync()
            self.comm.barrier()
    
    def close(self):
        """Close the MPI file."""
        if self.mpi_file is not None:
            self._save_metadata()
            self.mpi_file.Close()
            self.mpi_file = None


class ParallelHDF5Backend(AbstractStorageBackend):
    """
    Storage backend using Parallel HDF5 for hierarchical data storage.
    Excellent for large scientific datasets with structured data.
    Requires h5py with parallel support (built against parallel HDF5 library).
    """
    
    def __init__(self, file_path: str, comm, mode='a'):
        """
        Initialize Parallel HDF5 backend.
        
        Args:
            file_path: Path to the HDF5 file
            comm: MPI communicator (required)
            mode: File access mode ('r', 'w', 'a')
        """
        if comm is None:
            raise ValueError("Parallel HDF5 backend requires an MPI communicator")
        
        try:
            import h5py
            self.h5py = h5py
        except ImportError:
            raise ImportError("h5py is required for Parallel HDF5 backend. Install with: pip install h5py")
        
        self.file_path = file_path
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.mode = mode
        
        try:
            # Open HDF5 file with parallel driver
            self.h5file = h5py.File(file_path, mode, driver='mpio', comm=comm)
            
            # Create root group for data if it doesn't exist
            if 'data' not in self.h5file:
                self.h5file.create_group('data')
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error opening HDF5 file: {e}")
            print(f"[Rank {self.rank}] Note: h5py must be built with parallel HDF5 support")
            self.h5file = None
    
    def _get_dataset_name(self, key: str) -> str:
        """Generate HDF5 dataset path for a key."""
        # Sanitize key for HDF5 path
        safe_key = key.replace('/', '_')
        return f'data/{safe_key}'
    
    def put(self, key: str, value: Any, process_rank: int) -> bool:
        """Store data in HDF5 (prefer collective_put for better performance)."""
        if self.h5file is None:
            return False
        
        try:
            dataset_name = self._get_dataset_name(key)
            
            # Serialize non-array data
            import numpy as np
            if isinstance(value, np.ndarray):
                data = value
                is_array = True
            else:
                # Serialize to bytes and store as 1D uint8 array
                data = np.frombuffer(pickle.dumps(value), dtype=np.uint8)
                is_array = False
            
            # Delete existing dataset if present
            if dataset_name in self.h5file:
                del self.h5file[dataset_name]
            
            # Create dataset
            dset = self.h5file.create_dataset(dataset_name, data=data)
            dset.attrs['is_array'] = is_array
            dset.attrs['shape'] = data.shape if is_array else None
            dset.attrs['dtype'] = str(data.dtype)
            
            self.h5file.flush()
            return True
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in HDF5 put: {e}")
            return False
    
    def get(self, key: str, process_rank: int) -> Optional[Any]:
        """Retrieve data from HDF5."""
        if self.h5file is None:
            return None
        
        try:
            dataset_name = self._get_dataset_name(key)
            
            if dataset_name not in self.h5file:
                return None
            
            dset = self.h5file[dataset_name]
            data = dset[:]
            is_array = dset.attrs.get('is_array', True)
            
            if is_array:
                return data
            else:
                # Deserialize from bytes
                return pickle.loads(data.tobytes())
                
        except Exception as e:
            print(f"[Rank {self.rank}] Error in HDF5 get: {e}")
            return None
    
    def collective_put(self, items: Dict[str, Any], process_rank: int) -> Dict[str, bool]:
        """
        Collective put using Parallel HDF5.
        All processes must call this. Large arrays can be written in parallel chunks.
        """
        if self.h5file is None:
            return {key: False for key in items}
        
        results = {}
        import numpy as np
        
        try:
            # Each process writes its data
            for key, value in items.items():
                dataset_name = self._get_dataset_name(key)
                
                # Prepare data
                if isinstance(value, np.ndarray):
                    data = value
                    is_array = True
                else:
                    data = np.frombuffer(pickle.dumps(value), dtype=np.uint8)
                    is_array = False
                
                # Delete existing dataset if present (collective operation)
                if dataset_name in self.h5file:
                    del self.h5file[dataset_name]
                
                # Create dataset and write
                dset = self.h5file.create_dataset(dataset_name, data=data)
                dset.attrs['is_array'] = is_array
                dset.attrs['shape'] = data.shape if is_array else None
                dset.attrs['dtype'] = str(data.dtype)
                
                results[key] = True
            
            # Collective flush
            self.h5file.flush()
            self.comm.barrier()
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in collective put: {e}")
            for key in items:
                results[key] = False
        
        return results
    
    def collective_get(self, keys: List[str], process_rank: int) -> Dict[str, Optional[Any]]:
        """
        Collective get using Parallel HDF5.
        All processes must call this. Each can read different datasets in parallel.
        """
        results = {}
        
        try:
            for key in keys:
                dataset_name = self._get_dataset_name(key)
                
                if dataset_name in self.h5file:
                    dset = self.h5file[dataset_name]
                    data = dset[:]
                    is_array = dset.attrs.get('is_array', True)
                    
                    if is_array:
                        results[key] = data
                    else:
                        results[key] = pickle.loads(data.tobytes())
                else:
                    results[key] = None
            
            self.comm.barrier()
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in collective get: {e}")
            for key in keys:
                results[key] = None
        
        return results
    
    def delete(self, key: str, process_rank: int) -> bool:
        """Delete a dataset from HDF5."""
        if self.h5file is None:
            return False
        
        try:
            dataset_name = self._get_dataset_name(key)
            
            if dataset_name in self.h5file:
                del self.h5file[dataset_name]
                self.h5file.flush()
                return True
            return False
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error in delete: {e}")
            return False
    
    def exists(self, key: str) -> bool:
        """Check if dataset exists in HDF5."""
        if self.h5file is None:
            return False
        
        dataset_name = self._get_dataset_name(key)
        return dataset_name in self.h5file
    
    def clear(self) -> bool:
        """Clear all datasets from HDF5 file."""
        if self.h5file is None:
            return False
        
        try:
            # Delete all datasets in the data group
            if 'data' in self.h5file:
                del self.h5file['data']
                self.h5file.create_group('data')
            
            self.h5file.flush()
            self.comm.barrier()
            return True
            
        except Exception as e:
            print(f"[Rank {self.rank}] Error clearing: {e}")
            return False
    
    def sync(self):
        """Synchronize HDF5 file to disk."""
        if self.h5file is not None:
            self.h5file.flush()
            self.comm.barrier()
    
    def close(self):
        """Close the HDF5 file."""
        if self.h5file is not None:
            self.h5file.close()
            self.h5file = None


class DistributedDataServer:
    """
    Generic distributed data server supporting collective operations.
    
    This class provides a high-level interface for distributed data storage
    with support for batch operations and multiple storage backends.
    """
    
    def __init__(
        self,
        backend_type: StorageBackend,
        num_processes: int,
        process_rank: int,
        comm=None,
        **backend_kwargs
    ):
        """
        Initialize the distributed data server.
        
        Args:
            backend_type: Type of storage backend to use
            num_processes: Total number of processes in the distributed system
            process_rank: Rank of the current process (0 to num_processes-1)
            comm: MPI communicator (optional, for MPI-based applications)
            **backend_kwargs: Additional arguments for the storage backend
        """
        self.backend_type = backend_type
        self.num_processes = num_processes
        self.process_rank = process_rank
        self.comm = comm
        
        # Initialize the appropriate backend
        if backend_type == StorageBackend.DISTRIBUTED_MEMORY:
            self.backend = DistributedMemoryBackend(comm=comm, num_processes=num_processes)
        elif backend_type == StorageBackend.SHARED_DISK:
            if 'base_path' not in backend_kwargs:
                backend_kwargs['base_path'] = './shared_storage'
            self.backend = SharedDiskBackend(**backend_kwargs)
        elif backend_type == StorageBackend.DISTRIBUTED_DISK:
            if 'base_path' not in backend_kwargs:
                backend_kwargs['base_path'] = './distributed_storage'
            backend_kwargs['num_processes'] = num_processes
            self.backend = DistributedDiskBackend(**backend_kwargs)
        elif backend_type == StorageBackend.MPI_IO:
            if 'file_path' not in backend_kwargs:
                backend_kwargs['file_path'] = './mpi_data.dat'
            if comm is None:
                raise ValueError("MPI_IO backend requires an MPI communicator")
            self.backend = MPIIOBackend(comm=comm, **backend_kwargs)
        elif backend_type == StorageBackend.PARALLEL_HDF5:
            if 'file_path' not in backend_kwargs:
                backend_kwargs['file_path'] = './parallel_data.h5'
            if comm is None:
                raise ValueError("PARALLEL_HDF5 backend requires an MPI communicator")
            self.backend = ParallelHDF5Backend(comm=comm, **backend_kwargs)
        else:
            raise ValueError(f"Unknown backend type: {backend_type}")
    
    def put(self, key: str, value: Any) -> bool:
        """
        Store a single key-value pair.
        
        Args:
            key: Unique identifier for the data
            value: Data to store
            
        Returns:
            True if successful, False otherwise
        """
        return self.backend.put(key, value, self.process_rank)
    
    def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a single value by key.
        
        Args:
            key: Unique identifier for the data
            
        Returns:
            The stored value, or None if not found
        """
        return self.backend.get(key, self.process_rank)
    
    def collective_put(self, items: Dict[str, Any]) -> Dict[str, bool]:
        """
        Collective operation to store multiple key-value pairs.
        All processes must call this method. The backend ensures all I/O
        requests complete before returning.
        
        Args:
            items: Dictionary of key-value pairs to store
            
        Returns:
            Dictionary mapping keys to success status
        """
        # Delegate to backend's collective implementation
        results = self.backend.collective_put(items, self.process_rank)
        
        # Additional MPI barrier for coordination
        if self.comm is not None:
            self.comm.barrier()
        
        return results
    
    def collective_get(self, keys: List[str]) -> Dict[str, Optional[Any]]:
        """
        Collective operation to retrieve multiple values.
        All processes must call this method. The backend ensures all I/O
        requests complete before returning.
        
        Args:
            keys: List of keys to retrieve
            
        Returns:
            Dictionary mapping keys to their values (or None if not found)
        """
        # Delegate to backend's collective implementation
        results = self.backend.collective_get(keys, self.process_rank)
        
        # Additional MPI barrier for coordination
        if self.comm is not None:
            self.comm.barrier()
        
        return results
    
    def collective_delete(self, keys: List[str]) -> Dict[str, bool]:
        """
        Collective operation to delete multiple keys.
        
        Args:
            keys: List of keys to delete
            
        Returns:
            Dictionary mapping keys to success status
        """
        results = {}
        
        for key in keys:
            success = self.backend.delete(key, self.process_rank)
            results[key] = success
        
        # Synchronization barrier (if MPI is available)
        if self.comm is not None:
            self.comm.barrier()
        
        return results
    
    def exists(self, key: str) -> bool:
        """
        Check if a key exists in storage.
        
        Args:
            key: Unique identifier to check
            
        Returns:
            True if key exists, False otherwise
        """
        return self.backend.exists(key)
    
    def clear(self) -> bool:
        """
        Clear all data from storage (collective operation).
        
        Returns:
            True if successful, False otherwise
        """
        success = self.backend.clear()
        
        # Synchronization barrier (if MPI is available)
        if self.comm is not None:
            self.comm.barrier()
        
        return success
    
    def sync(self):
        """
        Synchronize all processes (barrier operation).
        Only effective when using MPI communicator.
        """
        if self.comm is not None:
            self.comm.barrier()
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the distributed data server.
        
        Returns:
            Dictionary with server information
        """
        return {
            'backend_type': self.backend_type.value,
            'num_processes': self.num_processes,
            'process_rank': self.process_rank,
            'has_mpi': self.comm is not None
        }


# Example usage and testing functions
def example_basic_usage():
    """Example of basic usage without MPI."""
    print("=== Basic Usage Example (Single Process) ===")
    
    # Create a server with distributed memory backend
    server = DistributedDataServer(
        backend_type=StorageBackend.DISTRIBUTED_MEMORY,
        num_processes=1,
        process_rank=0
    )
    
    # Single put/get
    server.put("key1", "value1")
    result = server.get("key1")
    print(f"Single get result: {result}")
    
    # Collective put (multiple items)
    items = {
        "data_1": [1, 2, 3, 4, 5],
        "data_2": {"name": "test", "value": 42},
        "data_3": "string data"
    }
    put_results = server.collective_put(items)
    print(f"Collective put results: {put_results}")
    
    # Collective get (multiple keys)
    keys = ["data_1", "data_2", "data_3"]
    get_results = server.collective_get(keys)
    print(f"Collective get results: {get_results}")
    
    # Server info
    info = server.get_info()
    print(f"Server info: {info}")


def example_shared_disk():
    """Example using shared disk backend."""
    print("\n=== Shared Disk Backend Example ===")
    
    server = DistributedDataServer(
        backend_type=StorageBackend.SHARED_DISK,
        num_processes=1,
        process_rank=0,
        base_path="./example_shared_storage"
    )
    
    # Store some data
    server.collective_put({
        "config": {"param1": 10, "param2": 20},
        "results": [100, 200, 300]
    })
    
    # Retrieve data
    data = server.collective_get(["config", "results"])
    print(f"Retrieved data: {data}")
    
    # Clean up
    server.clear()


def example_distributed_disk():
    """Example using distributed disk backend."""
    print("\n=== Distributed Disk Backend Example ===")
    
    # Simulate multiple processes
    num_procs = 4
    
    for rank in range(num_procs):
        server = DistributedDataServer(
            backend_type=StorageBackend.DISTRIBUTED_DISK,
            num_processes=num_procs,
            process_rank=rank,
            base_path="./example_distributed_storage"
        )
        
        # Each process stores its own data
        server.collective_put({
            f"proc_{rank}_data": f"Data from process {rank}",
            f"proc_{rank}_list": list(range(rank * 10, (rank + 1) * 10))
        })
        
        print(f"Process {rank} stored data")
    
    # Any process can retrieve any data (due to consistent hashing)
    server = DistributedDataServer(
        backend_type=StorageBackend.DISTRIBUTED_DISK,
        num_processes=num_procs,
        process_rank=0,
        base_path="./example_distributed_storage"
    )
    
    all_keys = [f"proc_{i}_data" for i in range(num_procs)]
    data = server.collective_get(all_keys)
    print(f"Process 0 retrieved all data: {data}")
    
    # Clean up
    server.clear()


if __name__ == "__main__":
    # Run examples
    example_basic_usage()
    example_shared_disk()
    example_distributed_disk()
    
    print("\n=== Examples completed ===")
