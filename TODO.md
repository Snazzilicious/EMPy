

See "unit tests"
# Immediate TODOs
* Make IO module
	* distributed memory, Shared file, shared disk, distributed disk
		* review AI sketches
	* Docstrings
		* use case of load into cache, then get local
* Execution module
	* move task arrangement here
	* can do essentially sequential execution
* Routines
	* Fill
	* GEMM - need to arrange
	* TRSM
	* GETRF

# Grand TODOs
* Untabbify
* V&V Tests
	* POSBR vs IPO not matching as well as expected
	* MFIE vs IPO plate not matching as well as expected
	* POSBR truth comparison broken
	* mie series expressions on wikipedia
	* mie python
* MPI support
	* Distributed Objects and RPCs
		* Pyro and Ray
	* C/C++ compatibility
		* requires build against Python's mpi
	* Which DAG to use?
		* Dask
		* Ray
		* Spark
		* home brew something
			* Simple BSP model
			* Need to honor task dependencies
			* Want to honor memory limits
			* Want to honor task priorities
	* Need "get task list" routines for GEMM, TRSM, GETRF
	* Need hMatrix serialization routines
* OOC support
	* Which library to use for storage?
		* HDF5
	* Ideally data loading/unloading will be simple extension of generic task list execution routine
	* Would like a caching layer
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
	* data stores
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
	* Inputs - need to review
	* IPO - admissiblity evaluator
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


