



class ExampleDataServer :
	def __init__():
		comm = ...
		cache = ...
		self._key_list = ...
		self._map_to_data = ... # This is the main question. Review all backends
		
	def generate_key():
		return new, unused key
	
	def get_local( key ):
		# find in cache
		
		else:
			raise KeyError(f"{key}")
	
	def collective_load_many( keys ):
		# find any keys in cache
		
		# evict as needed
		# may find that the object is a different size
		
		# obtain remaining objects
		# may raise key error
		# must service requests from other processes
		
		# doesn't return anything
	
	def collective_put_many( keys, vals ):
		# ensure keys are unique
		
		# find which keys are already in here
		# see if the value is the same size ...
		
		# Map data to where it will go
		
		# put it
	
	def owner_process( key ):
		return owner_rank
		return None # e.g. shared disk
		

# attended SC23,25 and am evaluating IO systems for an application upgrade
# TODO When are IO ops big and infrequent enough to not both with collective IO?
# The algorithmic simplicity of processes acquiring the data they need on their own without coordination appeals,
# but it has been emphasized that coordinated, collective IO is the best way to get disk performance.
# In each superstep, each process needs a few objects of size 10s of GB from disk.
# There may be some overlap in which objects are needed by the various processes.


class ExampleDataServer :
	Entry = namedtuple('Entry',['value','dirty'])
	
	def __init__( self, capacity=3 ):
		self._store = OrderedDict()
		
		self._getters = [ .. ]
		self._putters = [ .. ]
	

	def get_data( self, task ):
		data_requests = task.requested_data()
		
		if len(data_keys) > self._capacity:
			raise ValueError(f"Cannot cache {len(data_keys)} objects with capacity limit of {self._capacity}")
		
		# Find any data that is in cache
		gotten_data = {}
		misses = []
        for key in data_requests:
            if key in self._store:
                self._store.move_to_end(key)
                gotten_data[key] = self._store[key].value
                if 'w' in data_requests[key]:
                	self._store[key].dirty = True
            else:
                misses.append(key)
		
		# Evict as needed
		self.evict( len(self.store)+len(misses)-self._capacity )
		
		# Get missing data
		addtl_data = self.read_in( { k : data_requests[k] for k in misses } )
		for k in addtl_data:
			gotten_data[k] = addtl_data[k]

		# Attach to task
		task.attach_data( gotten_data )
	
	def read_in( self, to_read ):
		# TODO map to_read to appropriate getters
		
		gotten_data
		for getter,keys in zip(self.getters,sorted_keys):
			data = getter.get( keys )
			for k,d in zip(keys,data):
				gotten_data[k] = d
				self._store[ k ] = Entry( d, 'w' in to_read[k] )
		
		return gotten_data
	

	def write_out( self, to_write ):
		# TODO map to_write to appropriate putters
		
		for putter,key_vals in zip(self.putters,sorted_key_vals):
			putter.put( key_vals )
	
	
	def evict( self, n ):
		to_write = {}
		for _ in range( min(n,len(self._store)) ):
			lru_key, lru_entry = self._store.popitem(last=False)
			if lru_entry.dirty:
				to_write[ lru_key ] = lru_entry.value
		
		self.write_out( to_write )
		
		
	def clear( self ):
		# write out all dirty elements in cache
		self.evict( len(self._store) )
		
		
