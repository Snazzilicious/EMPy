
V&V
ACA
unk -> domains mapping
	cluster
	generic filler
	RWGs (basis function attribution)
	generic integration

* Bug in Input design
	* incompatible with POSBR framework
	* should really support incremental calculation
		* one excitation at a time
		* adds to "out" argument
		* can be a separate method to the bulk operation
* V&V Tests
	* TODO
		1. Script to run full array of test-case x method x frequency - script is written
			a. Store this somewhere as reference for change-detection
			b. Produce timing report
			c. feature to run subset would be nice
		2. Script to do change detection
			a. just test all datasets
		3. Script to do inter-method comparison
			a. Quantitative
				i.   Plate: MFIE to all asymptotics
				ii.  EFIE to MFIE: all
				iii. Sphere & cylinder: IPO to all asymptotics
				iv.  Hybrid better than or equal to IPO in all cases
			b. Qualitative
				i.   The rest may be too much
				ii.  MFIE to IPO for all
				iii. IPO to POSBR for all
		4. Script to conduct trusted-reference qualitative comparison
			a. MFIE to Full wave
			b. POSBR to ray-tracing code
	* create a report
	* save reference data somehow
		* probably separately
	* Get timing too
	* Compare MFIE to full wave reference
		* sphere
		* cylinder
		* tooth
		* beware H vs E
	* Compare to POSBR to posbr reference
		* sphere
		* cylinder
		* tooth
		* plate
		* dihedral
	* Compare IPO to MFIE
		* sphere
		* cylinder
		* tooth
		* (identical) plate
		* (identical) dihedral
	* Compare POSBR to IPO
		* sphere
		* cylinder
		* tooth
		* (identical) plate
		* (identical) dihedral
	* Compare EFIE to MFIE: beware H vs E
		* (identical) sphere
		* (identical) cylinder
		* (identical) tooth
		* (identical) plate
		* (identical) dihedral
	* Compare Hybrid to MFIE
		* (identical) plate
		* (identical) dihedral
	* Full wave and asymptotic reference
	* flat plate for asymptotics
		* All mfie methods should match
	* Simple Dihedral
		* matrix and ray methods will differ
		* mfie matrix methods should match
	* Tooth
		* 200 & 400 MHz
	* Something asymmetric
	* Compare EFIE to MFIE
	* mie series expressions on wikipedia
	* mie python
	* Should create automated "compare corresponding results"
* Basis functions
	* update mfie fill to use basis function mapping
		* _After_ V&V is in place
	* Map to domains - done
	* get quadrature points & weights - done
		* organized by Triangle
		* ( npts, nTris, 3 )
	* Evaluate RWGs
		* and divergence
	* Integrate Green's function
		* try to only evaluate R once for each pair of points
	* consider kwargs for additional, basis-specific parameters
* Hierarchical clustering
	* operate on just points
	* consider combining with visibility clustering
	* need to write ACA
* Remove 'Util' from module names
* Docstrings
	* Inputs
	* EM
	* POSBR
	* IPO
	* hmath
* PyTests
	* Mesh readers & writers
	* farfields
	* spherical to/from cartesian
* Generalize observation calculations
	* express currents as function over the mesh
	* require abstracting out basis functions
	* require way to evaluate on the mesh
	* require generalized integration routine
* Standardized Output format
	* With multiple frequencies
* MPI support
	* Distributed Objects and RPCs
		* Pyro and Ray
	* C/C++ compatibility
		* requires build against Python's mpi
* Pythonic installation
	* and build
* Performance profiling and improvment
	* Use out= in numpy routines
* Replace `faces` with `elements`


#### Modules
* Inputs
	* cmdline
	* input file
	* scene element definitions
	* job recipes
	* excitation matching
	* monostatic sweep
* Mesh - done
* EM
	* get farfield
	* spherical waves
	* doc strings not all complete
* Results
	* make visualizations
	* read various results files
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



