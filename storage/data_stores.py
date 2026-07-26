
from abc import abstractmethod
from mpi4py import MPI
from collections import namedtuple, OrderedDict
import pickle
import h5py
import shelve
import hashlib


# attended SC23,25 and am evaluating IO systems for an application upgrade
# TODO When are IO ops big and infrequent enough to not both with collective IO?
# The algorithmic simplicity of processes acquiring the data they need on their own without coordination appeals,
# but it has been emphasized that coordinated, collective IO is the best way to get disk performance.
# In each superstep, each process needs a few objects of size 10s of GB from disk.
# There may be some overlap in which objects are needed by the various processes.

class DataStoreBase :
    """
    Base class for data stores.
    """
    CacheEntry = namedtuple('Entry',['value','dirty'])

    def __init__( self, comm=MPI.COMM_WORLD, capacity=5 ):
        self.comm = comm
        self._cache = OrderedDict()
        self._capacity = capacity
        
    def get_loaded( self, key ):
        """
        Retrieve a loaded key from the cache.
        Raises KeyError if key is not in cache.
        This is not a collective operation - can be called by any process at any time.
        """
        entry = self._cache[key]
        self._cache.move_to_end(key)
        return entry.value

    def collective_load_many( self, keys ):
        """
        Load multiple keys into the cache. Values can be accessed via get_loaded().
        This is a collective operation that must be called by all processes.
        """

        if len(keys) > self._capacity:
            raise ValueError(f"Cannot cache {len(keys)} objects with capacity limit of {self._capacity}")
        
        # find any keys in cache
        misses = set()
        for key in keys:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                misses.add(key)
        
        # evict as needed
        self.evict( max(0, len(self._cache)+len(misses)-self._capacity) )

        # Load the missing objects
        # may throw exception if load fails ( e.g. key not found)
        loaded = self._load_implementation( misses )
        for (k, v) in loaded.items():
            self._cache[ k ] = self.CacheEntry( v, False )
        
    @abstractmethod
    def _load_implementation( self, keys ):
        # may raise key error
        # must service requests from other processes
        pass
        

    def collective_put_many( self, keys_vals ):
        """
        Store multiple key-value pairs.
        This is a collective operation that must be called by all processes.
        Keys must be unique across all processes.
        """
        # get all keys from all processes
        all_keys = self.comm.allgather( [k for k in keys_vals] )
        
        # make sure each key shows up on at most 1 process
        for i in range(self.comm.size):
            if i == self.comm.rank:
                continue
            for k in all_keys[i]:
                if k in keys_vals:
                    raise ValueError(f"Key '{k}' shows up on multiple processes, {i} and {self.comm.rank}")

                # eliminate any stale cached copies of newly put data
                if k in self._cache:
                    entry = self._cache[k]
                    if entry.dirty:
                        raise ValueError(f"Value for key '{k}' on process {self.comm.rank} not flushed before overwrite on process {i}")
                    else:
                        self._cache.move_to_end(k)
                        self._cache.popitem(last=True)


        # find which keys are already in here
        not_in_cache = []
        for key, v in keys_vals.items():
            if key in self._cache:
                # assume every 'put' is dirty
                self._cache[key] = self.CacheEntry( v, True )
                self._cache.move_to_end(key)
            else:
                not_in_cache.append(key)

        to_cache_begin = max(0, len(not_in_cache)-self._capacity)
        to_cache_end = len(not_in_cache)
        to_put_begin = 0
        to_put_end = to_cache_begin

        # cache elements -capacity:None
        self.evict( max( 0, len(self._cache)+len(not_in_cache)-self._capacity) )
        keys_to_cache = not_in_cache[to_cache_begin:to_cache_end]
        self._cache.update({ k : self.CacheEntry( keys_vals[k], True ) for k in keys_to_cache })
        
        # put elements 0:-capacity
        keys_to_put = not_in_cache[to_put_begin:to_put_end]
        self._put_implementation( { k : keys_vals[k] for k in keys_to_put } )

    @abstractmethod
    def _put_implementation( self, keys_vals ):
        # may  ensure keys are unique (cannot put from multiple procs simultaneously)
        # must service requests from other processes
        # see if the value is the same size (if that matters)
        #    handle it if that matters
        pass
    
    def evict( self, n ):
        """
        Evict n keys from the cache.
        If the key is dirty, it will be written to disk.
        This is a collective operation - must be called by all processes.
        """
        to_write = {}
        for _ in range( min(n,len(self._cache)) ):
            lru_key, lru_entry = self._cache.popitem(last=False)
            if lru_entry.dirty:
                to_write[ lru_key ] = lru_entry.value
        
        self._put_implementation( to_write )
        
    def flush_cache( self ):
        """
        Write out all dirty elements in cache.
        This is a collective operation - must be called by all processes.
        """
        self._put_implementation( { k : e.value for k, e in self._cache.items() if e.dirty } )
        # mark clean
        for k,e in self._cache.items():
            self._cache[k] = self.CacheEntry( e.value, False )
    
    def clear_cache( self ):
        """
        Clear all data from cache.
        This is a collective operation - must be called by all processes.
        """
        self.evict( len(self._cache) )
    
    def owner_rank(self, key: str):
        return None
        

class DataStoreDistributedMemory(DataStoreBase) :
    """
    Storage backend using distributed memory with cross-process communication.
    Each process maintains its own local storage, but can access data from
    other processes via MPI communication. Keys are distributed across processes
    using consistent hashing.
    """
    
    def __init__(self, comm, capacity=5):
        """
        Initialize distributed memory backend.
        
        Args:
            comm: MPI communicator (required for cross-process access)
            num_processes: Total number of processes
        """
        super().__init__(comm,capacity)
        self.local_storage = {}
        
        
    def owner_rank(self, key: str) -> int:
        """Determine which process owns a given key using consistent hashing."""
        key_hash = int(hashlib.md5(key.encode()).hexdigest(), 16)
        return key_hash % self.comm.size
    

    def _load_implementation( self, keys: set ):
        """
        Internal implementation of loading keys.
        This is a collective operation - must be called by all processes.
        """
        loaded = {}
        requests = []
        for k in keys:
            owner = self.owner_rank( k )
            if owner == self.comm.rank :
                loaded[k] = self.local_storage[k]
            else:
                requests.append( (k, owner, self.comm.rank) )
        
        all_requests = self.comm.allgather( requests )
        all_requests = [ r for l in all_requests for r in l ]
        
        # TODO sort all_requests to minimize blocking
        
        for k, sender, recver in all_requests:
            if self.comm.rank == sender :
                self.comm.send( self.local_storage[k], recver )
            elif self.comm.rank == recver:
                loaded[k] = self.comm.recv( source=sender )
        
        return loaded
    

    def _put_implementation( self, keys_vals ):
        """
        Internal implementation of putting keys.
        This is a collective operation - must be called by all processes.
        """
        
        requests = []
        for k, v in keys_vals.items():
            owner = self.owner_rank( k )
            if owner == self.comm.rank :
                self.local_storage[k] = v
            else:
                requests.append( (k, self.comm.rank, owner) )
        
        all_requests = self.comm.allgather( requests )
        all_requests = [ r for l in all_requests for r in l ]
        
        # TODO sort all_requests to minimize blocking
        
        for k, sender, recver in all_requests:
            if self.comm.rank == sender :
                self.comm.send( keys_vals[k], recver )
            elif self.comm.rank == recver:
                self.local_storage[k] = self.comm.recv( source=sender )
        



class DataStoreDistributedDisk(DataStoreDistributedMemory) :
    def __init__( self, filename, comm, capacity=5):
        super().__init__(comm=comm, capacity=capacity)
        self.local_storage = shelve.open( filename, protocol=pickle.HIGHEST_PROTOCOL )

    def close( self ):
        """
        Close the data store.
        This is a collective operation - must be called by all processes.
        """
        self.local_storage.close()



class DataStoreMPIIO(DataStoreBase) :
    """
    Storage backend using MPI-IO for parallel file I/O.
    All processes write to a single shared file using MPI collective I/O operations.
    Excellent for large-scale parallel applications with very large data.
    """
    
    def __init__(self, file_path: str, comm, max_object_size=1e9, capacity=5):
        """
        Initialize MPI-IO data store.
        
        Args:
            file_path: Path to the shared MPI file
            comm: MPI communicator (required)
            max_object_size: Maximum size of an object (default: 1e9 bytes)
            capacity: Maximum number of objects to cache (default: 5)
        """
        super().__init__(comm,capacity)
        
        self.file_path = file_path
        self.max_object_size = max_object_size
        
        # Metadata: key -> (offset, size) mapping
        self.next_offset = 0
        self.offsets = {}
        
        # Open or create the MPI file
        amode = MPI.MODE_CREATE | MPI.MODE_RDWR
        self.mpi_file = MPI.File.Open(comm, file_path, amode)
    

    def _load_implementation( self, keys: set ):
        """
        Internal implementation of loading keys.
        This is a collective operation - must be called by all processes.
        """
        num_collective_reads = self.comm.allreduce( len(keys), op=MPI.MAX )
        num_adtl_reads = num_collective_reads - len(keys)

        # get from disk
        loaded = {}
        for key in keys:
            offset, size = self.offsets[key]
            data = bytearray(size)
            self.mpi_file.Read_at_all(offset, data)
            loaded[key] = pickle.loads(bytes(data))
        
        # help get from disk
        for _ in range(num_adtl_reads):
            data = bytearray(0)
            self.mpi_file.Read_at_all(0, data)
        
        return loaded


    def _put_implementation( self, keys_vals ):
        """
        Internal implementation of putting keys.
        This is a collective operation - must be called by all processes.
        """
        # get all keys from all processes
        all_keys = self.comm.allgather( [k for k in keys_vals] )
        
        num_collective_writes = max([ len(l) for l in all_keys ])
        num_adtl_writes = num_collective_writes - len(keys_vals)
        
        all_keys = [ k for l in all_keys for k in l ]
        
        # make new offset entries for new keys, leave size unknown for now
        for key in all_keys:
            if not key in self.offsets:
                self.offsets[key] = (self.next_offset, None)
                self.next_offset += self.max_object_size
        
        # write my keys
        new_sizes={}
        for k in keys_vals:
            data = pickle.dumps(keys_vals[k])

            if len(data) > self.max_object_size:
                raise ValueError(f"Object {k} is too large (len {len(data)}, max {self.max_object_size})")
            
            new_sizes[k] = len(data)
            offset, size = self.offsets[k]
            self.mpi_file.Write_at_all(offset, data)
        
        # help with other processes
        for _ in range(num_adtl_writes):
            data = bytearray(0)
            self.mpi_file.Write_at_all(0, data)

        # after writes, sync sizes for all keys (new and old) on all processes
        all_new_sizes = self.comm.allgather( new_sizes )
        for l in all_new_sizes:
            for k, s in l.items():
                self.offsets[k] = (self.offsets[k][0], s)


    def close(self):
        """Close the MPI file."""
        self.mpi_file.Close()



class DataStoreHDF5(DataStoreBase) :
    def __init__(self, file_path: str, comm, capacity=5):
        """
        Initialize HDF5 data store.
        
        Args:
            file_path: Path to the shared HDF5 file
            comm: MPI communicator (required)
            capacity: Maximum number of objects to cache (default: 5)
        """
        super().__init__(comm,capacity)
        
        self.file_path = file_path

        self.h5file = h5py.File(file_path, 'w', driver='mpio', comm=comm)
        self.dset_group = self.h5file.create_group('data')
    

    def _get_dataset_name(self, key: str) -> str:
        """Generate HDF5 dataset path for a key."""
        # Sanitize key for HDF5 path
        safe_key = key.replace('/', '_')
        return safe_key

    
    def _load_implementation( self, keys : set ):
        """
        Internal implementation of loading keys.
        This is a collective operation - must be called by all processes.
        """
        loaded = {}
        for key in keys:
            dataset_name = self._get_dataset_name(key)
            data = self.dset_group[dataset_name][:]
            loaded[key] = pickle.loads(data.tobytes())
        return loaded


    def _put_implementation( self, keys_vals ):
        """
        Internal implementation of putting keys.
        This is a collective operation - must be called by all processes.
        """
        num_collective_writes = self.comm.allreduce( len(keys_vals), op=MPI.MAX )

        key_list = list(keys_vals.keys())
        for i in range(num_collective_writes):
            if i < len(key_list):
                k = key_list[i]
                v = keys_vals[k]
                data=pickle.dumps(v)
                len_data = len(data)
            else:
                k = None
                data = None
                len_data = -1

            all_ops = self.comm.allgather( (k, len_data) )

            # update all dataset shapes and existence
            for op_rank, (key, size) in enumerate(all_ops):
                if size == -1:
                    continue

                dset_name = self._get_dataset_name(key)
                if dset_name in self.dset_group:
                    dset = self.dset_group[dset_name]
                    if size != dset.shape[0]:
                        dset.resize(size, axis=0)
                else:
                    dset = self.dset_group.create_dataset(dset_name, shape=(size,), maxshape=(None,), compression="gzip", compression_opts=4)
            
            # write the data if applicable
            if data is not None:
                dset_name = self._get_dataset_name(k)
                dset = self.dset_group[dset_name]
                dset[:] = data


    def close(self):
        """Close the HDF5 file."""
        self.h5file.close()


        
        
