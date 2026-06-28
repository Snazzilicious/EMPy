
import mpi4py
from collections import namedtuple, OrderedDict


# attended SC23,25 and am evaluating IO systems for an application upgrade
# TODO When are IO ops big and infrequent enough to not both with collective IO?
# The algorithmic simplicity of processes acquiring the data they need on their own without coordination appeals,
# but it has been emphasized that coordinated, collective IO is the best way to get disk performance.
# In each superstep, each process needs a few objects of size 10s of GB from disk.
# There may be some overlap in which objects are needed by the various processes.

class DataStoreBase :
    CacheEntry = namedtuple('Entry',['value','dirty'])

    def __init__( self, mpi_comm, capacity=5 ):
        self.comm = mpi_comm
        self._cache = OrderedDict()
        self._capacity = capacity
        self._map_to_data = ... # This is the main question. Review all backends
        
    def generate_key():
        return new, unused key
    
    def get_local( self, key ):
        entry = self._cache[key]
        self._cache.move_to_end(key)
        return entry.value

    def collective_load_many( self, keys ):
        if len(keys) > self._capacity:
            raise ValueError(f"Cannot cache {len(keys)} objects with capacity limit of {self._capacity}")
        
        # find any keys in cache
        misses = []
        for key in keys:
            if key in self._cache:
                self._cache.move_to_end(key)
                if 'w' in keys[key]:
                    self._cache[key].dirty = True
            else:
                misses.append(key)
        
        # evict as needed
        self.evict( max(0, len(self._cache)+len(misses)-self._capacity) )
        
        # obtain remaining objects
        # need to add to cache
        self._cache[ k ] = self.CacheEntry( d, 'w' in keys[k] )
        # may raise key error
        # must service requests from other processes
        
        # doesn't return anything
    
    def collective_put_many( self, keys, vals ):
        # ensure keys are unique
        
        # find which keys are already in here
        # see if the value is the same size ...
        
        # Map data to where it will go
        
        # put it
        
        # doesn't return anything
    
    
    def evict( self, n ):
        to_write = {}
        for _ in range( min(n,len(self._cache)) ):
            lru_key, lru_entry = self._cache.popitem(last=False)
            if lru_entry.dirty:
                to_write[ lru_key ] = lru_entry.value
        
        self.collective_put_many( to_write )
        
        
    def flush_cache( self ):
        # write out all dirty elements in cache
        self.evict( len(self._cache) )
    

    def owner_process( key ):
        return owner_rank
        return None # e.g. shared disk
        


        
        
