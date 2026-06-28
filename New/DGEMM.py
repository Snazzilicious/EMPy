

# dhMatrix stores all of its data in a key-value store
	# should assume all operations are collective
	# should be able to generate key names
	# gets & puts should support multiple keys
		# can use some sort of future mechanism to queue operations
		# can do all of the io during the synchronize/progress call
	# should support resizing values


# Assuming this is identical on all processes
class dhMatrix:
    """Distributed hierarchical matrix (dhMatrix) container.

    Represents a coarse distributed tree where leaves are standard sequential
    hMatrix instances, distributed across MPI ranks.
    """
    def __init__(self, n_rows, n_cols, min_block_size=256, dtype=np.complex128):
        
		self._min_block_size = min_block_size
        
        self._connectivity = [None]
        self._types = ["Zero"]
        self._shapes = [ (n_rows,n_cols) ]
        self._data_keys = []
        self._free_key_inds = []
        self._dtype = dtype
    
    """Instance methods
    """
    def shape( self, node=None ):
        if node is None:
            return self.shape( self.root_node() )
        else:
            return self._shapes[ node._node_index ]

    @property
    def dtype( self ):
        return self._dtype
    
    def min_block_size( self ):
        return self._min_block_size
    
    def root_node( self ):
        return TreeIterator( self, 0 )

    def insert_leaf_key(self, node, key=None):
        self.validate_iterator(node)
        btype = self.block_type(node)
        
        if btype != "Zero" and btype != "Leaf":
            raise ValueError(f"Cannot insert Leaf into {btype}")
        
        if key is not None:
            if self._connectivity[ node._node_index ] is None :
                mat_ind = self.insert__data_key( key )
                self._connectivity[ node._node_index ] = np.zeros( (1,1), dtype=np.uint64 )
                self._connectivity[ node._node_index ][0,0] = mat_ind
            else:
                key_ind = self._connectivity[node._node_index][0,0]
                self._data_keys[key_ind] = key
        self._types[ node._node_index ] = "Leaf"

    def get_leaf_data_key( self, node ):
    
        if self.block_type(node) != "Dense":
            raise ValueError("Requested dense data from non-Dense node.")
        mat_ind = self._connectivity[node._node_index][0,0]
        return self._matrices[mat_ind]
        
        self.validate_iterator(node)
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        key_ind = self._connectivity[node._node_index][0,0]
        return self._data_keys[key_ind]

    def get_leaf_data( self, node, data_store ):
        self.validate_iterator(node)
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        
        key = self.get_leaf_data_key( node )
        hmat = data_store.get_local( key )
        if hmat.shape() != self.shape( node ) :
        	raise ValueError(f"hMatrix's shape {hmat.shape()} does not match node shape {self.shape(node)}")
        
        return hmat





# can run this on master then broadcast task list to run - have to match iterators up to hMatrix
# or run on all processes identically
def dhMatrixGEMM(alpha, A, B, C, data_server, max_rank=None, tol=1e-5):
	
	# XXX Should actually limit task graph size by calling execute within queueing loop
		# keep running tally of size
	# 1 Queue up operations
	# 2 sort by node of C
	# 3 organize by owner of node of C
	# 4 execute
	
	job_stack = [ ( A, B, C ) ]
	tasks = []
	while len(job_stack) > 0 :
		if len(tasks) > max_task_list_size:
			execute_task_list( tasks )
			tasks = []
		
		# TODO Queue up all operations
	
	execute_task_list( tasks )
	


class GEMMTask :
	def __init__( self, alpha, A, B, C ):
		self.alpha = alpha
		
		self.A = A
		self.B = B
		self.C = C
		
	def required_data_keys( self ):
		return { self.A.get_data_key() : 'r', self.B.get_data_key() : 'r', self.C.get_data_key() : 'rw' }
	
	def __call__( self, data_store ):
	
		A = self.A.get_data( data_store )
		B = self.B.get_data( data_store )
		C = self.C.get_data( data_store )
	
		hMatrixGEMM( self.alpha, A, B, C )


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
		
		


def execute_task_list( task_graph, data_server ):
	
	for level in task_graph:
		my_tasks = [ task for task in level if task.executor_rank == my_rank ]
		
		data_server.comm.all_reduce( len(my_tasks), MAX, n_tasks )
		
		for task in my_tasks:
			# get all operands
			data_needs = task.required_data_keys()
			data_server.collective_load_many( data_needs )
			
			# do operation
			task( data_server )
		
		for _ in range(len(my_tasks),n_tasks):
			# help get all operands
			data_server.collective_load_many( {} )

	data_server.clear() # XXX
			
	
