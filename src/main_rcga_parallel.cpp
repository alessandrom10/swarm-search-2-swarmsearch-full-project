#include "RealCodedGA.hpp"
#include "functions.cpp"
#include <mpi.h>
#include <iostream>
#include <vector>
#include <memory>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // --- Problem Definitions ---
    unsigned int dim = 30; // Using a slightly lower dimension for speed
    std::vector<std::unique_ptr<TestFunction>> functions;
    functions.push_back(std::make_unique<Sphere>(dim));
    functions.push_back(std::make_unique<Rosenbrock>(dim));
    functions.push_back(std::make_unique<Rastrigin>(dim));
    functions.push_back(std::make_unique<Ackley>(dim));

    // --- RCGA Parameters ---
    double eta_c = 20.0;
    double eta_m = 20.0;
    int population_size = 100; // Increased population size for harder problems
    int sync_interval = 50;   
    StopCriterion stop(100000, 1e-9);

    for (const auto& f_ptr : functions) {
        if (rank == 0) {
            std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
            std::cout << "Running RCGA on: " << f_ptr->get_name() << std::endl;
            std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
        }

        // --- Run Optimization ---
        OutputObject result = rcga_mpi(*f_ptr, stop, eta_c, eta_m, population_size, sync_interval);

        // --- Output Results ---
        if (rank == 0) {
            result.terminal_info();
            std::cout << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}
