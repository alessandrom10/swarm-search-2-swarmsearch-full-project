/**
 * @file main_rcga_parallel.cpp
 * @brief Parallel implementation of Real-Coded Genetic Algorithm.
 *
 * This file contains the main function for running the parallel version of the
 * Real-Coded Genetic Algorithm (RCGA). It uses MPI for parallelization.
 * The program takes command-line arguments to configure the RCGA solver and the
 * test functions to be used.
 */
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
#include <sstream>

/**
 * @brief Main function for the parallel RCGA solver.
 *
 * @param argc Number of command-line arguments.
 * @param argv Array of command-line arguments.
 * @return 0 on success, 1 on error.
 *
 * The command-line arguments are:
 * - <dim>: Dimensionality of the problem.
 * - <population_size>: Size of the population.
 * - <max_iter>: Maximum number of iterations.
 * - <tol>: Tolerance for stopping criterion.
 * - <eta_c>: Distribution index for crossover.
 * - <eta_m>: Distribution index for mutation.
 * - <function_names>: Comma-separated list of function names, or 'all'.
 */
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if (argc < 8) {
        if (rank == 0) {
            std::cerr << "Usage: " << argv[0] << " <dim> <population_size> <max_iter> <tol> <eta_c> <eta_m> <function_names>" << std::endl;
            std::cerr << "function_names: a comma-separated list of function names, or 'all'.\n";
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
    std::string functions_str = argv[7];
    int sync_interval = 50;
    StopCriterion stop(max_iter, tol);

    // Factory Definition
    std::unordered_map<std::string,
                        std::function<std::unique_ptr<TestFunction>(unsigned int)>>
        factory;

    factory["Sphere"] = [](unsigned int dim) { return std::make_unique<Sphere>(dim); };
    factory["Ellipsoid"] = [](unsigned int dim) { return std::make_unique<Ellipsoid>(dim); };
    factory["SumOfDiffPowers"] = [](unsigned int dim) { return std::make_unique<SumOfDiffPowers>(dim); };
    factory["DropWave"] = [](unsigned int dim) { return std::make_unique<DropWave>(dim); };
    factory["Weierstrass"] = [](unsigned int dim) { return std::make_unique<Weierstrass>(dim); };
    factory["Alpine1"] = [](unsigned int dim) { return std::make_unique<Alpine1>(dim); };
    factory["Ackley"] = [](unsigned int dim) { return std::make_unique<Ackley>(dim); };
    factory["Griewank"] = [](unsigned int dim) { return std::make_unique<Griewank>(dim); };
    factory["Rastrigin"] = [](unsigned int dim) { return std::make_unique<Rastrigin>(dim); };
    factory["HappyCat"] = [](unsigned int dim) { return std::make_unique<HappyCat>(dim); };
    factory["HGBat"] = [](unsigned int dim) { return std::make_unique<HGBat>(dim); };
    factory["Rosenbrock"] = [](unsigned int dim) { return std::make_unique<Rosenbrock>(dim); };
    factory["HighCondElliptic"] = [](unsigned int dim) { return std::make_unique<HighCondElliptic>(dim); };
    factory["Discus"] = [](unsigned int dim) { return std::make_unique<Discus>(dim); };
    factory["BentCigar"] = [](unsigned int dim) { return std::make_unique<BentCigar>(dim); };
    factory["PermdbFunc"] = [](unsigned int dim) { return std::make_unique<PermdbFunc>(dim); };
    factory["Schafferf7Func"] = [](unsigned int dim) { return std::make_unique<Schafferf7Func>(dim); };
    factory["ExpSchafferF6"] = [](unsigned int dim) { return std::make_unique<ExpSchafferF6>(dim); };
    factory["RotatedHyper"] = [](unsigned int dim) { return std::make_unique<RotatedHyper>(dim); };
    factory["Schwefel"] = [](unsigned int dim) { return std::make_unique<Schwefel>(dim); };
    factory["SumOfDifferentPowers2"] = [](unsigned int dim) { return std::make_unique<SumOfDifferentPowers2>(dim); };
    factory["XinSheYang1"] = [](unsigned int dim) { return std::make_unique<XinSheYang1>(dim); };
    factory["Schwefel221"] = [](unsigned int dim) { return std::make_unique<Schwefel221>(dim); };
    factory["Schwefel222"] = [](unsigned int dim) { return std::make_unique<Schwefel222>(dim); };
    factory["Salomon"] = [](unsigned int dim) { return std::make_unique<Salomon>(dim); };
    factory["ModifiedRidge"] = [](unsigned int dim) { return std::make_unique<ModifiedRidge>(dim); };
    factory["Zakharov"] = [](unsigned int dim) { return std::make_unique<Zakharov>(dim); };
    factory["ModifiedXinSheYang3"] = [](unsigned int dim) { return std::make_unique<ModifiedXinSheYang3>(dim); };
    factory["ModifiedXinSheYang5"] = [](unsigned int dim) { return std::make_unique<ModifiedXinSheYang5>(dim); };
    
    std::vector<std::string> function_names;
    if (functions_str == "all") {
        for (const auto& pair : factory) {
            function_names.push_back(pair.first);
        }
    } else {
        std::stringstream ss(functions_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            function_names.push_back(item);
        }
    }

    for (const auto& name : function_names) {
        auto it = factory.find(name);
        if (it == factory.end()) {
            if (rank == 0) {
                std::cerr << "Function " << name << " not found in factory.\n";
            }
            continue;
        }
        auto f_ptr = it->second(dim);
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
