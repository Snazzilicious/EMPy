

See "unit tests"
# Immediate TODOs
* Routines
	* Fill
		* Tests
	* GEMM
		* add arrange
		* separate out task queueing
		* Include execution when task list gets too big
		* pass through settings arguments
		* Tests
	* TRSM
		* add arrange
		* separate out task queueing
		* Include execution when task list gets too big
		* pass through settings arguments
		* Tests
	* GETRF
		* add arrange
		* pass through settings arguments
		* Tests
	* Review unified execution framework

# Grand TODOs
* Untabbify
* V&V Tests
	* POSBR vs IPO not matching as well as expected
	* MFIE vs IPO plate not matching as well as expected
	* POSBR truth comparison broken
	* mie series expressions on wikipedia
	* mie python
* MPI & OOC support
	* Warning: Disconnected Cache & Storage in DataStoreDistributedMemory
		* When a process requests a key owned by another process, the owner serves the request in _load_implementation by fetching directly from its local storage:
			`self.comm.send( self.local_storage[k], recver )`
		* However, if the owner process itself recently modified k via collective_put_many, the updated value resides in the owner's cache (self._cache) as a dirty entry and has not yet been flushed to self.local_storage. The requester will therefore receive stale data or encounter a KeyError.
		* Need to make sure that all processes have the latest values in local storage, not just in cache. A potential fix is to flush all dirty entries to local storage before sending them to other processes. This could be done in _load_implementation by adding a loop that iterates over all keys in the cache and flushes any dirty entries to local storage.
	* Warning: Memory Exhaustion with Pickling 10s of GB
		* All three backends serialize and deserialize Python objects using pickle.dumps and pickle.loads. For the developer's target workload of objects sized 10s of GB, running pickle.dumps on a 20+ GB object requires allocating another contiguous 20 GB block of system memory to hold the serialized bytes object. This will trigger massive memory overhead, thrashing, and likely Out-Of-Memory (OOM) failures.
		* Fix: Pickle Protocol 5 Out-of-Band Buffers
			* If the objects are heterogeneous Python structures (e.g., nested dicts/classes holding large arrays) and you must use pickle, you should use Pickle Protocol 5 (introduced in Python 3.8), which supports out-of-band serialization of buffers.
			* The Fix: Extract the large memory buffers (like NumPy arrays) out-of-band during the pickling process to prevent them from being copied into the main pickle byte stream.
			* should then manually copy to persistant io buffer
			* May need 'big' versions of send/recv
		* Try: wrapping a persistant buffer in a BytesIO object to dump/load to/from without reallocating.
	* Future feature: Reusable/persistant data stores
		* Add 'mode' argument to constructors to open file as 'append' or 'read'
		* Add ability to save and reload object and its metadata
	* C/C++ compatibility
		* requires build against Python's mpi
* Basis functions
	* unk -> domains -> pts mapping
	* Generic integrator
		* offload pts and wts responsibility
			* for each domain
				* get pts,wts
				* for each pt,wt
					* sum += wt * f( pt )
		* update farfield calculations
		* what about POSBR?
	* Generic evaluation
	* Integrate Green's function _this is the tough one_
		* try to only evaluate R once for each pair of points
		* test convergence in order
	* consider kwargs for additional, basis-specific parameters
* Remove 'Util' from module names
* Unit tests
	* Clean up MPI
		* only print results on master somehow?
		* Mark / skip tests based on # of MPI
			* skip MFIE fill test
		* Want to be able to run all "MPI" tests with one command
	* OOChMatrix
		* fill
		* GEMM
		* TRSM
		* GETRF
	* ACA
		* improve consistency with tolerance
* Hybrid
	* Find mom regions
		* update routines to use graph interface
		* User input mechanism
	* Cluster based on mesh IDs
	* Fill based on mesh IDs
* EFIE filler
* Docstrings
	* hMatrix(Base) - need to review
		* OOChMatrix workflow w/ data_store
	* Inputs - need to review
	* IPO - admissiblity evaluator
* hmath improvements
	* Generic traversal algorithms
	* Use visitor model for single-tree traversals
		* Clustering
		* Fill
	* move subtree methods to hMatrix
		* extract subtree
		* estimate subtree size
	* Use manual stack or true recursion consistently
* Slicable base class
	* for matrices
	* support strided access?
	* support lists of indices?
	* for
		* hMatrix
		* TreeIterator
		* Slice
		* MFIEBasicMatrixFiller
		* MFIEBasicRHSFiller
		* NumpyWrapper
		* can call .slice method
* Pythonic installation
	* and build
* Performance profiling and improvement
	* Use out= in numpy routines
	* lineprofiler
* Time domain method
	* formulate admissiblity condition first
	* then write the code


#### Modules
* Inputs
	* handle duplicate excitations in monostatic_sweep and trajectory
* EM
	* spherical waves
* Results
	* make visualizations
	* Handle multiple frequencies in output files
* MOM
	* Integral kernels _this is the challenge_
	* unknown -> domains -> eval pts & wts
	* RWG fill
* IPO
	* all pairs visibility
	* Iterative solver
* POSBR
	* `const` iterators
	* `const` methods in Ray interfaces
* data_stores
	* DAOS based store
	* Pickle Protcol 5
* ReWrite Stars
	* hMath
		* Might want to add sparse matrices to hMatrix
		* OOChMatrix
			* how to construct
			* how to slice
		* OOC routines
			* GEMM
			* TRSM
			* GETRF
	* Parallelism mechanism
		* Keep in mind, no branching in algorithms - maybe
		* Note pickling functions & classes just saves the name, not the whole definition
		* Matmul: parallelize over entries in C
			* Note: Result isn't guaranteed to fit in original allocation
		* LU Factor
		* LU Solve
	* IO mechanism (mainly for OOC matrix)
		* Assurance of honorance of memory limits
		* Assume have a PFS e.g. Lustre
	* Checkpointing system
		* might be easier if have a list of tasks
		* Ideally tracks diffs between check points
		* Ideally transparent, e.g. a decorator
	* Fill
		* Integrals


