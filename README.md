# Comparison of parallelized gradient-free stochastic continuous optimization

This project is a C++ implementation of several swarm intelligence and evolutionary algorithms for optimization problems. It was developed for the Advanced Methods for Scientific Computing course of High Performance Computing Engineering.

The main goal of this project is to implement and compare the performance of serial and parallel versions of these algorithms.

## Algorithms Implemented

The following algorithms are implemented in both serial and parallel (using MPI) versions:

*   **Particle Swarm Optimization (PSO)**: A population-based stochastic optimization technique inspired by the social behavior of bird flocking or fish schooling.
*   **Real Coded Genetic Algorithm (GA)**: A search heuristic that is inspired by Charles Darwin’s theory of natural evolution. This algorithm reflects the process of natural selection where the fittest individuals are selected for reproduction in order to produce offspring of the next generation.
*   **Covariance Matrix Adaptation Evolution Strategy (CMA-ES)**: An evolutionary algorithm for difficult non-linear non-convex black-box optimization problems in continuous domain.
*   **Differential Evolution (DE)**: A metaheuristic that optimizes a problem by iteratively trying to improve a candidate solution with regard to a given measure of quality.

## Project Structure

The project is organized as follows:

```
├── src/
│   ├── main_serial           # Serial executable
│   ├── main_parallel         # Parallel executable
│   ├── Makefile              # Makefile for building the project
│   ├── main_serial.cpp       # Main file for the serial version
│   ├── main_parallel.cpp     # Main file for the parallel version
│   ├── pso_serial.cpp        # Serial implementation of PSO
│   ├── pso_mpi.cpp           # Parallel implementation of PSO
│   ├── functions.cpp         # Objective functions for optimization
│   ├── interfaces.cpp        # Interfaces for the algorithms
│   ├── interfaces.hpp
│   ├── methods.hpp
│   ├── particle.hpp
│   ├── utilities.hpp
│   ├── plots.py              # Python script for plotting results
│   ├── run_plots.py          # Python script for running plots
│   └── run_tests.sh          # Bash script for running extensive tests
└── ...
```

## How to Build

To build the project, you need a C++ compiler and an MPI implementation (e.g., Open MPI).

Clone the repository using:
```bash
git clone https://github.com/alessandrom10/swarm-search-2-swarmsearch-full-project.git
```

Enter into the folder containing the `amsc_mk_2025.sif` container and run:
```bash
apptainer shell --cleanenv <amsc container.sif file>
```

Navigate to the `src` and inside the apptainer shell and run:
```bash
make distclean
make
```

To run an example, run in the same apptainer shell:
```bash
./run_extensive_tests.sh --algorithms "cmaes de rcga pso" --dims 3 --n_points 20 --max_iters 10000 --error_tols 0.001 --n_cores 1 2 --functions Sphere --n_tests 1 --eta_c_values 20 --eta_m_values 20 --cmaes_v 1
```

In general tests can be performed with this script using this command template:
```bash
./run_extensive_tests.sh --algorithms <algorithm_list> --n_tests <number_of_tests> --dims <dimension_list> --n_points <swarm_size_list> --max_iters <max_iterations_list> --error_tols <tolerance_list> --eta_c_values <eta_c_list> --eta_m_values <eta_m_list> --cmaes_v <cmaes_version> --n_cores <core_list> --functions <function_list>
```

To clean the build files:
```bash
make clean
```

## Authors

Francesco Calzona, Alessandro Masini
