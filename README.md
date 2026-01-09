# Swarm Search and Optimization

This project is a C++ implementation of several swarm intelligence and evolutionary algorithms for optimization problems. It was developed for the Advanced Methods for Scientific Computing course in the Master in High Performance Computing Engineering.

The main goal of this project is to implement and compare the performance of parallel and serial versions of these algorithms.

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

Navigate to the `src` directory and run the following commands:

To build both the serial and parallel executables:
```bash
make all
```

To build only the serial executable:
```bash
make serial
```

To build only the parallel executable:
```bash
make parallel
```

To clean the build files:
```bash
make clean
```

## How to Run

You can run the executables directly with the required parameters.

### Serial Version
```bash
./main_serial <dim> <n_points> <max_iter> <error_tol>
```

### Parallel Version
```bash
mpiexec -np <n_cores> ./main_parallel <dim> <n_points> <max_iter> <error_tol>
```

### Parameters
-   `<dim>`: Dimension of the problem.
-   `<n_points>`: Number of particles/individuals in the population.
-   `<max_iter>`: Maximum number of iterations.
-   `<error_tol>`: Error tolerance for stopping criteria.
-   `<n_cores>`: Number of cores to use for the parallel version.

## How to Run Tests

The project includes a bash script `run_tests.sh` to run extensive tests over the different algorithms and their versions.

To run the tests, execute the script with the desired parameters:
```bash
./run_tests.sh --n_tests 5 --dim 3 4 --n_points 50 100 --max_iter 100 --error_tol 0.001 --n_cores 2 4
```

This will run the serial version for 1 core and the parallel version for the specified number of cores. The script will generate a `run_parameters.json` file with all the parameter combinations.

## Plotting Results

The project also includes Python scripts for plotting the results. The C++ programs output `.csv` files that can be used by the plotting scripts.

To generate the plots, you can run:
```bash
python3 run_plots.py
```
Make sure you have the required Python libraries installed (e.g., `matplotlib`, `pandas`).

## Authors

Francesco Calzona, Alessandro Masini
