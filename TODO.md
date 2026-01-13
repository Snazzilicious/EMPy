
ACA
cluster
generic filler


* Input file
	* Use JSON
		* casename
		* scene w/
			* mesh
			* units
			* frequency
		* excitation
			* plane
				* polarization
			* sphere
				* polarization and amplitude
			* multi
		* Observation angles
	* Need SceneDefinitions module
		* need excitation types
		* specify observations
		* frequency parsing
		* angle sweeps
* Revise input system
	* cmdline > Input file
	* scenes > contained excitations > global excitations
* Remove 'Util' from module names
* Docstrings
	* EM
	* POSBR
	* IPO
	* hmath
* PyTests
	* Mesh readers & writers
	* farfields
	* spherical to/from cartesian
* V&V Tests
* build system
	* `g -fPIC -shared nanortlib.cpp -o nanortlib.so`
* Standardized Output format
	* With multiple frequencies
* MPI support
	* Distributed Objects and RPCs
		* Pyro and Ray
* EFIE
	* get constant on scalar term right
	* test against `mfie`


#### Modules
* Inputs
	* cmdline
	* input file
	* scene element definitions
	* job recipes
* Mesh - done
* EM
	* get farfield
	* spherical waves
	* doc strings not all complete
* Results
	* write observation arrays
	* read various results files
	* Handle multiple frequencies in output files
* Geometry - needs complete docstrings
* Logging - done
* MOM
	* Integral kernels
	* Matrix construction
	* RHS construction
* IPO
	* all pairs visibility
	* plane wave visibility
	* sparse solver
	* Iterative solver
	* IPO initial currents
		* remove from EM
* POSBR
	* construct initial rays
	* `const` iterators
	* `const` methods in Ray interfaces
	* PO currents
		* remove from EM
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


#### Verification
* mie series expressions on wikipedia
* mie python

