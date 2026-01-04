#include "RealCodedGA.hpp"
#include "functions.cpp"
#include "interfaces.hpp"
#include <mpi.h>
#include <iostream>
#include <vector>
#include <memory>
#include <string>
#include <unordered_map>
#include <functional>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc < 7) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " <dim> <population_size> <max_iter> <tol> <eta_c> <eta_m>" << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // Problem Definitions
    unsigned int dim = std::atoi(argv[1]);
    int population_size = std::atoi(argv[2]);
    unsigned int max_iter = std::atoi(argv[3]);
    double tol = std::atof(argv[4]);
    double eta_c = std::atof(argv[5]);
    double eta_m = std::atof(argv[6]);
    int sync_interval = 50;
    StopCriterion stop(max_iter, tol);

    // Factory Definition
    std::unordered_map<std::string,
                        std::function<std::unique_ptr<TestFunction>(unsigned int)>>
        factory;

    factory["Sphere"] = [](unsigned int dim) { return std::make_unique<Sphere>(dim); };
    factory["Rosenbrock"] = [](unsigned int dim) { return std::make_unique<Rosenbrock>(dim); };
    factory["Rastrigin"] = [](unsigned int dim) { return std::make_unique<Rastrigin>(dim); };
    factory["Ackley"] = [](unsigned int dim) { return std::make_unique<Ackley>(dim); };

    std::vector<std::string> function_names = {"Sphere", "Rosenbrock", "Rastrigin", "Ackley"};

    for (const auto& name : function_names) {
        auto f_ptr = factory[name](dim);
        if (rank == 0) {
            std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
            std::cout << "Running RCGA on: " << f_ptr->get_name() << std::endl;
            std::cout << "+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++" << std::endl;
        }

        // Run Optimization
        OutputObject result = rcga_mpi(*f_ptr, stop, eta_c, eta_m, population_size, sync_interval);

        // Output Results
        if (rank == 0) {
            result.terminal_info();
            result.output_to_file();
            std::cout << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}
