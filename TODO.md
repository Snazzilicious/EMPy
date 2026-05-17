
Write generic MOM
	ACA (clustering)
		write ACA algorithm
	unk -> domains mapping
		filler interface
		Start with centroid method, then do RWGs
		generic integration - offload pts and wts responsibility
Make distributed
	look up distributed graph
	look up schedulers

Revise connectivity & MOM regions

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
	* Map to domains
	* Integrate Green's function _this is the tough one_
		* try to only evaluate R once for each pair of points
		* test convergence in order
	* consider kwargs for additional, basis-specific parameters
* Hierarchical clustering
	* will need Hybrid vis evaluator
	* need to write ACA - Need to test
	* Need `filler` interface
* Remove 'Util' from module names
* Docstrings
	* Inputs
	* POSBR
	* IPO
	* hmath
	* MOM
* PyTests
	* Mesh readers & writers
	* spherical to/from cartesian
* MPI support
	* Distributed Objects and RPCs
		* Pyro and Ray
	* C/C++ compatibility
		* requires build against Python's mpi
* Pythonic installation
	* and build
* Performance profiling and improvement
	* Use out= in numpy routines
	* lineprofiler
* Replace `faces` with `elements`
* Time domain method
	* formulate admissiblity condition first
	* then write the code


#### Modules
* Inputs
	* docstrings
	* handle duplicate excitations in monostatic_sweep and trajectory
* Mesh - done
* EM
	* spherical waves
* Results
	* make visualizations
	* Handle multiple frequencies in output files
* Geometry - needs complete docstrings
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



