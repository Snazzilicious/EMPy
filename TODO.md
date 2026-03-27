
V&V
ACA (clustering)
	test cluster tree
	write make hMatrix
	write make ipo hMatrix
	write ACA algorithm
unk -> domains mapping
	filler interface
	generic integration - offload pts and wts responsibility

* V&V Tests
	* TODO
		1. Adtl quantitative tests
			a. EFIE to MFIE: all (beware E vs H)
			b. Hybrid better than or equal to IPO in all cases
			c. add Hybrid in select cases
		2. Script to do inter-method qualitative comparison
			a. The rest may be too much
			b. MFIE to IPO for all
			c. IPO to POSBR for all
		3. Script to conduct trusted-reference qualitative comparison
			a. MFIE to Full wave - done
			b. POSBR to ray-tracing code
	* create a report - done
		* With timing too
	* Full wave and asymptotic reference
	* mie series expressions on wikipedia
	* mie python
* Basis functions
	* update mfie fill to use basis function mapping
		* _After_ V&V is in place
	* Map to domains - done
	* Integrate Green's function
		* try to only evaluate R once for each pair of points
	* consider kwargs for additional, basis-specific parameters
* Hierarchical clustering
	* consider combining with visibility clustering
		* leave admissibility evaluator abstract
			* define ACA evaluator somewhere in hmath
			* define IPO vis evaluator in IPO
		* admissibility evaluator should say what kind of block
			* Zero, Dense, LowRank, etc
	* need to write ACA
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
* Standardized Output format
	* With multiple frequencies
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
	* user a pandas dataframe probably instead of dict
* Merge MFIE-based methods into 1
	* Maybe freeze simple_* versions for instructional purposes (move to Old/)
	* Use hMatrix instead of dense or sparse
	* Might want to add sparse matrices to hMatrix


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
	* Integral kernels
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



