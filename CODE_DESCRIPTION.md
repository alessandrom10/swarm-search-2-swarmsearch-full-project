# Workspace Code Description

This workspace contains a C++17 project that compares serial and MPI-parallel
implementations of multiple gradient-free, stochastic optimization algorithms.
The code is meant for benchmarking on standard continuous test functions and
produces per-run convergence logs and summary metrics.

## Scope and purpose

- Implements PSO, Real-Coded Genetic Algorithm (RCGA), CMA-ES, and Differential
  Evolution (DE) in both serial and MPI variants.
- Provides a suite of benchmark functions (sphere, ackley, rastrigin, etc.) for
  continuous optimization with known optima.
- Produces run logs and per-iteration convergence traces under `tests/`.
- Includes a bash driver to sweep parameter grids across algorithms and
  functions.

## Structure overview

- `src/interfaces.hpp` and `src/interfaces.cpp` define the core abstractions:
  `TestFunction`, `StopCriterion`, and `OutputObject` (terminal and file output).
- `src/functions.cpp` defines all benchmark functions as `TestFunction`
  subclasses (compiled and also included into the mains).
- `src/methods.hpp` provides algorithm function prototypes.
- `src/pso_serial.cpp` and `src/pso_mpi.cpp` implement PSO.
- `src/RealCodedGA_serial.cpp` and `src/RealCodedGA_parallel.cpp` implement RCGA.
- `src/cmaes_serial.cpp` and `src/cmaes_mpi.cpp` implement CMA-ES (two MPI
  variants, with a version selector).
- `src/de_serial.cpp` and `src/de_parallel.cpp` implement DE.
- `src/main_*` files are CLI entry points for each algorithm and mode.
- `src/support_cmaes.hpp` contains linear-algebra helpers for CMA-ES.
- `src/run_extensive_tests.sh` sweeps parameters across algorithms/functions.
- `src/Makefile` builds separate serial/parallel executables (PSO, RCGA, CMA-ES,
  DE).

## Build and runtime dependencies

Based on `src/Makefile` and includes:

- MPI (e.g., OpenMPI) for parallel executables.
- Eigen for linear algebra in CMA-ES.
- LAPACK/LAPACKE and OpenBLAS/ScaLAPACK for eigendecomposition and BLAS.
- A C++17 compiler.

## Data flow and outputs

- Each `main_*` parses CLI parameters, constructs a set of benchmark functions
  via a factory map, and runs the selected solver(s).
- Algorithms return an `OutputObject` containing best solution, fitness,
  convergence history, iteration count, and execution time.
- `OutputObject::output_to_file()` writes to:
  `tests/<algorithm>/<function>/<dim>/<n_points>/<n_cores>/test_N.txt`
  with one line per iteration.

## Algorithms at a glance

- **PSO**: Velocity and position updates with inertia weight decreasing
  linearly from `W_MAX` to `W_MIN` (`src/pso_serial.cpp`,
  `src/pso_mpi.cpp`).
- **RCGA**: Tournament selection, SBX crossover, polynomial mutation, and
  `(mu + lambda)` elitism (`src/RealCodedGA_serial.cpp`,
  `src/RealCodedGA_parallel.cpp`).
- **CMA-ES**: Standard covariance matrix adaptation with eigendecomposition for
  sampling (`src/cmaes_serial.cpp`, `src/cmaes_mpi.cpp`).
- **DE**: Mutation with three distinct individuals, binomial crossover, and
  selection by fitness (`src/de_serial.cpp`, `src/de_parallel.cpp`).

## Known drawbacks and likely coding errors

1) **Argument parsing bug (DE serial)**  
   `src/main_de_serial.cpp` checks `argc < 7` but then reads `argv[7]`.  
   Running with 7 arguments (missing function list) will access out of bounds.

2) **Argument order mismatch (CMA-ES parallel)**  
   `src/main_cmaes_parallel.cpp` usage says:
   `<dim> <n_points> <max_iter> <delta_x> <function_names> <cmaes_v>`, but the
   code reads `cmaes_v` from `argv[5]` and functions from `argv[6]`, effectively
   swapping them. This leads to wrong parsing unless the caller uses the
   reversed order.

3) **Weierstrass constant term is over-subtracted**  
   In `src/functions.cpp` (class `Weierstrass`), the constant term is subtracted
   inside a loop over `i` and multiplied by `dim`, which makes the constant term
   `dim` times too large (effectively `dim * dim` scaling instead of `dim`).

4) **Division by zero for 1D in SumOfDifferentPowers2**  
   `src/functions.cpp` (class `SumOfDifferentPowers2`) uses
   `i / (D - 1)` without handling `D == 1`, causing a divide-by-zero when the
   dimension is 1.

5) **Uninitialized broadcast in CMA-ES MPI v1**  
   In `src/cmaes_mpi.cpp` (`cmaes_mpi_1`), `Container` is only populated inside
   the eigendecomposition update block. The code broadcasts `Container` every
   iteration regardless, so most iterations may broadcast uninitialized data to
   other ranks (corrupting `BD`, `xmean`, `gbest_pos`, `sigma`).

6) **Unsynchronized stopping in RCGA MPI**  
   `src/RealCodedGA_parallel.cpp` checks `stop.should_stop` locally without an
   MPI-wide consensus. Ranks can exit the loop at different iterations and then
   hit collective calls (`MPI_Allreduce`/`MPI_Bcast`) at different times,
   risking deadlocks.

7) **DE requires population_size >= 4, but not validated**  
   `src/de_serial.cpp` and `src/de_parallel.cpp` select three distinct indices
   via repeated random draws. With small populations (e.g., < 4), these loops
   can become infinite or invalid, but the code does not guard against it.

8) **Non-uniform dimension selection in DE**  
   `src/de_serial.cpp` and `src/de_parallel.cpp` choose `j_rand` using a
   distribution over the population size and then modulo the dimension. This
   biases selection when `population_size` is not a multiple of `dim`.

9) **Reproducibility vs. randomness**  
   `src/pso_serial.cpp` uses a fixed seed (`std::mt19937 gen(42)`), so every run
   is identical. This is good for reproducibility but can be a drawback for
   statistical benchmarking if not explicitly documented.

10) **Portability and build hygiene**  
   - `src/functions.cpp` relies on `M_PI`, which is non-standard in C++ without
     platform-specific defines.
   - `src/support_cmaes.hpp` includes `bits/stdc++.h` and uses `using namespace
     std;` in a header, which is non-portable and can pollute namespaces.
   - The project includes `src/functions.cpp` directly in each `main_*` while
     also compiling it as a separate translation unit (via the Makefile),
     which is fragile and atypical; it should be a header or a separately
     compiled library.

11) **Documentation drift**  
   `README.md` references files like `plots.py`, `run_plots.py`, and
   `utilities.hpp` that are not present in this workspace, which may confuse
   new users or break scripted workflows.
