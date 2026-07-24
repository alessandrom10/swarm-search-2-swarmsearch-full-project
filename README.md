# Comparison of Parallelized Gradient-Free Stochastic Continuous Optimization

This project is a C++ implementation of several swarm intelligence and evolutionary algorithms for high-performance optimization problems. It was developed for the Advanced Methods for Scientific Computing course of High Performance Computing Engineering.

**Relevance to Computer Vision & 3D AI:**
While designed as a general-purpose High-Performance Computing (HPC) solver, highly optimized, parallelized gradient-free algorithms are foundational for complex Computer Vision pipelines. Algorithms like CMA-ES and PSO are heavily utilized in non-differentiable rendering, robust camera pose estimation (SLAM), structural alignment in point clouds, and optimizing complex 3D environments (like 3D Gaussian Splatting) where traditional gradient-based methods are noisy, unstable, or computationally unfeasible.

The main goal of this project is to implement, parallelize (using MPI), and benchmark the performance of these metaheuristic algorithms under heavy computational loads.

## Algorithms Implemented

The following algorithms are implemented in both serial and parallel (using MPI) versions:

*   **Particle Swarm Optimization (PSO)**: A population-based stochastic optimization technique inspired by the social behavior of bird flocking or fish schooling. (Highly effective in robust 3D point cloud registration and multi-view stereo optimization).
*   **Real Coded Genetic Algorithm (GA)**: A search heuristic inspired by Charles Darwin’s theory of natural evolution. This algorithm reflects the process of natural selection where the fittest individuals are selected for reproduction to produce offspring of the next generation.
*   **Covariance Matrix Adaptation Evolution Strategy (CMA-ES)**: An evolutionary algorithm for difficult non-linear non-convex black-box optimization problems in continuous domains. (A state-of-the-art solver often used in visual computing for tuning non-differentiable rendering pipelines and hyperparameter search).
*   **Differential Evolution (DE)**: A metaheuristic that optimizes a problem by iteratively trying to improve a candidate solution with regard to a given measure of quality.

## Project Structure

The project is organized as follows:

```text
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
