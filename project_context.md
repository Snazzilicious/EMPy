# EMPy: Electromagnetics Python

EMPy (Electromagnetics Python) is a Computational Electromagnetics (CEM) solver library written in Python, designed to simulate electromagnetic wave propagation, scattering, and radiation. It implements physical formulations like the Method of Moments (MOM), Iterative Physical Optics (IPO), and Physical Optics with Shooting and Bouncing Rays (POSBR). To scale efficiently, EMPy utilizes Hierarchical Matrices (H-matrices) and Adaptive Cross Approximation (ACA) for linear algebra, reducing computational complexity from quadratic/cubic to sub-quadratic.

---

## 📂 Codebase Directory Map

### Root Modules & Scripts

| File | Type | Description |
| :--- | :--- | :--- |
| [`__init__.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/__init__.py) | Python Module | Exposes the main submodules under the `EMPy` namespace (aliased as `ep`). |
| [`MOM.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/MOM.py) | Core Physics | Electric Field (EFIE) and Magnetic Field (MFIE) Integral Equation formulations. Defines Gauss-Legendre numerical quadrature over triangular faces, Rao-Wilton-Glisson (RWG) basis function mappings, and basic matrix/RHS fillers. |
| [`IPO.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/IPO.py) | Core Physics | Iterative Physical Optics solver routines, admissibility evaluators, and iterative calculations. |
| [`POSBR.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/POSBR.py) | Core Physics | Physical Optics and Shooting and Bouncing Rays (SBR) solvers for high-frequency scattering. |
| [`EM_Utils.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/EM_Utils.py) | Core Math/Physics | Electromagnetic formulas: Helmholtz Green's functions (standard, far-field, and singularity-extracted), wave conversions, scattered E/H far-field calculators, and decibel-square-meter (dBsm) RCS conversions. |
| [`MeshUtils.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/MeshUtils.py) | Core Geometry | Mesh loader (e.g. OBJ parser), centroid/normal computation, area calculations, local basis constructions, and edge connectivity maps. |
| [`Geometry.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/Geometry.py) | Core Geometry | Geometric helper routines, including spherical coordinate transformations (`r_hat`, `x_angle_hat`, `z_angle_hat`). |
| [`Inputs.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/Inputs.py) | CLI & Config | Parsing of JSON input specifications (frequency, mesh source, observations, monostatic/bistatic directions, trajectory settings). |
| [`ResultsUtils.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/ResultsUtils.py) | Post-processing | Handles output formatting, far-field transformations, and writing results to H5 files. |
| [`Logging.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/Logging.py) | Utility | Provides clean, formatted stdout logging for solver stages. |
| [`TODO.md`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/TODO.md) | Documentation | Current project roadmap, unresolved issues, and design goals. |

### Subdirectories

*   **[`hmath/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath)**: Hierarchical Mathematics engine.
    *   [`hMatrix.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrix.py): Core hierarchical matrix container defining blocks (`Zero`, `Dense`, `LowRank`, and recursive `H` structures) and tree-based slice walk algorithms.
    *   [`clustering.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/clustering.py): Builds a PCA-based binary spatial bounding tree of unknown centroids (`ClusterTreeNode`) and partitions matrices based on admissibility criteria (e.g., `SeparableAdmissibility`).
    *   [`hMatrixGEMM.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrixGEMM.py), [`hMatrixGETRF.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrixGETRF.py), [`hMatrixTRSM.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrixTRSM.py): Block LU factorization, Matrix Multiplication, and Triangular Solver routines optimized for hierarchical blocks.
    *   [`hMatrix_fill.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrix_fill.py) & [`hMatrix_todense.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/hmath/hMatrix_todense.py): Low-rank approximation filling interfaces (incorporating ACA) and conversions to dense NumPy arrays.
*   **[`RayTracing/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/RayTracing)**: C++ acceleration for shooting and bouncing rays.
    *   Wraps the header-only **NanoRT** library into `libnanortlib.so` via [`nanortlib.cpp`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/RayTracing/nanortlib.cpp) to execute rapid ray-mesh intersection tests using Bounding Volume Hierarchies (BVH).
*   **[`formulations/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/formulations)**: Mathematical references.
    *   Contains LaTeX source documents (`formulation.tex`, `PO_MOM_Formulation.tex`, `TDIE_formulation.tex`, `sparseMOMFormulation.tex`) outlining the electromagnetic formulation derivations.
*   **[`Tests/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/Tests)**: pytest suite.
    *   Verifies core components including ACA filling, H-matrix math correctness, clustering, geometry, and ray tracing.
*   **[`New/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/New)**: Prototype playground.
    *   Contains experimental C++ implementations of the H-matrix mathematical operations (`hMatrix.cpp`, `hMatrixGEMM.cpp`, etc.) and new formulation entrance scripts (e.g. Plasma simulation, Surface TDIE).

---

## ⚡ Core Architecture & Computational Flow

A typical solver flow (e.g., in [`simple_mom.py`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/simple_mom.py)) runs as follows:

```mermaid
graph TD
    A[Read JSON Config via Inputs] --> B[Load OBJ Mesh via MeshUtils]
    B --> C[Compute basis parameters & centroids]
    C --> D[Construct PCA Cluster Tree of unknowns]
    D --> E[Create hMatrix and partition based on Admissibility]
    E --> F[Fill matrix via ACA & Filler interfaces]
    F --> G[Perform Block GETRF LU Factorization]
    G --> H[Run Block TRSM to solve for currents J]
    H --> I[Compute Observables & write H5 Output]
```

### 1. Matrix Clustering & Partitioning
*   **Cluster Tree**: Unknown centers (centroid coordinates) are grouped spatially using Principal Component Analysis (PCA-1) and recursively split along block boundaries as close to the halfway point as possible.
*   **Admissibility**: The `SeparableAdmissibility` condition evaluates whether the distance between two cluster centers is large relative to their diameters:
    $$\text{diam} < \eta \times \text{dist}$$
    If met, the interaction is marked as `LowRank` (represented via factors $L$ and $R$ compressed using Adaptive Cross Approximation); otherwise, the sub-blocks are recursively checked until they reach the `min_block_size` and are filled as `Dense`.

### 2. Slicing & Fillers
Impedance matrices and RHS fields are constructed lazily using a **Filler** pattern.
*   `MFIEBasicMatrixFiller` uses Numba-parallelized (`@njit(parallel=True)`) loops to calculate Green's function interactions between source and test elements.
*   Fillers are evaluated by calling them or slicing them (e.g., `filler[row_slice, col_slice]`), which returns a new sub-slice filler that walks down the H-matrix tree.

### 3. Solver Phase
Instead of constructing a dense matrix, solver algebra uses recursive block decompositions:
*   `GETRF(p, M)`: Computes the in-place LU factorization of H-matrix $M$ with row pivoting $p$.
*   `TRSM("L", "L"/"U", p, M, B)`: Performs back-substitution solves on H-matrix RHS $B$.

---

## 🛠 Guidelines for Future Sessions & Agents

### 1. Maintain Slicing Conventions
*   H-matrices (`hMatrix` and `Slice` classes) enforce strict slicing rules.
*   Slice limits **must** align precisely with hierarchical block boundaries (i.e. checked using `on_block_boundary`).
*   Only unit-stride slices (`stride=1`) are supported.

### 2. High Performance & Numba
*   Heavy numerical operations (e.g., matrix fillers, numerical integration) should leverage NumPy vectors or Numba `@njit(parallel=True)` decorators.
*   Use in-place operations with `out` parameters (e.g., `np.vecdot(..., out=...)`) to avoid large temporary memory allocations during matrix filling or evaluation.

### 3. C++ Extensions & Compilations
*   The C++ ray tracer in `RayTracing/` requires compilation if changes are made to `nanortlib.cpp` or wrapper interfaces.
*   Experimental C++ structures under `New/` serve as targets for migrating the performance-critical parts of the `hmath` linear algebra suite.

### 4. Verification and Validation (V&V)
*   Always run `pytest` inside the [`Tests/`](file:///wsl.localhost/Ubuntu-24.04/home/iholloway/EMPy/Tests) directory before committing architectural changes.
*   Review accuracy discrepancies noted in `TODO.md` (e.g. `POSBR vs IPO` comparison, `TRSM` upper triangular precision).
