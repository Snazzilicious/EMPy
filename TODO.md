
Write generic MOM
	unk -> domains -> pts mapping
		filler interface
		Start with centroid method, then do RWGs
		generic integration - offload pts and wts responsibility
			make integrator class, i.e. slice
			for each domain
				get pts,wts
				for each pt,wt
					sum += wt * f( pt )
			what about POSBR?
		generic evaluation
			make evaluator class, i.e. slice
		Start with full dense evaluator/integrator
			then make a slicable one and compare to full dense
	EFIE filler

See "unit tests"

Mesh class
	use getattr/setattr to reduce duplication for tris & tets
	update connectivity routines
	and then MOM regions

* Untabbify
* V&V Tests
	* POSBR vs IPO not matching as well as expected
	* MFIE vs IPO plate not matching as well as expected
	* POSBR truth comparison broken
	* mie series expressions on wikipedia
	* mie python
* Basis functions
	* create a new MOM exe
		* Can start with just dense
		* combining ipo and hybrid (and EFIE)
			* Freeze simple_* versions for instructional purposes (maybe move to Old/)
			* Use hMatrix instead of dense or sparse
			* Might want to add sparse matrices to hMatrix
	* Generic integrator
		* update farfield calculations
	* Integrate Green's function _this is the tough one_
		* try to only evaluate R once for each pair of points
		* test convergence in order
	* consider kwargs for additional, basis-specific parameters
* Hierarchical clustering
	* will need Hybrid vis evaluator
* Remove 'Util' from module names
* Unit tests
	* ACA
		* improve consistency with tolerance
* Docstrings
	* Inputs - need to review
	* IPO - admissiblity evaluator
* Slicable base class
	* for matrices
	* support strided access?
	* support lists of indices?
	* for
		* hMatrix
		* MFIEBasicMatrixFiller
		* MFIEBasicRHSFiller
		* NumpyWrapper
* MPI support
	* Distributed Objects and RPCs
		* Pyro and Ray
	* C/C++ compatibility
		* requires build against Python's mpi
	* Which DAG to use?
		* Dask
		* Spark
		* home brew something
	* Note that task dependencies are not yet honored in the DH Matrix routines.
	* Want generic task list/graph execution routine
	* need get task list routines for GEMM, TRSM, GETRF
	* need hMatrix serialization routines
* OOC support
	* Which library to use for storage?
		* HDF5
	* Ideally data loading/unloading will be simple extension of generic task list execution routine
	* Would like a caching layer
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
* Mesh - done
* EM
	* spherical waves
* Results
	* make visualizations
	* Handle multiple frequencies in output files
* Logging - done
* MOM
	* Integral kernels _this is the challenge_
	* Matrix construction
	* RHS construction
	* unknown -> domains -> eval pts & wts
	* constant basis fill
	* RWG fill
* IPO
	* all pairs visibility
	* Iterative solver
* POSBR
	* `const` iterators
	* `const` methods in Ray interfaces
* ReWrite Stars
	* hMath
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
	* Clustering
	* Fill
		* ACA
			* OOC ACA
		* Integrals
		* Filler object interface


