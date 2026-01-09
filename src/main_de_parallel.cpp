/**
 * @file main_de_parallel.cpp
 * @brief Parallel implementation of Differential Evolution algorithm.
 *
 * This file contains the main function for running the parallel version of the
 * Differential Evolution (DE) algorithm. It uses MPI for parallelization.
 * The program takes command-line arguments to configure the DE solver and the
 * test functions to be used.
 */

#include "functions.cpp"
#include "methods.hpp"
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <sstream>

/**
 * @brief Main function for the parallel DE solver.
 *
 * @param argc Number of command-line arguments.
 * @param argv Array of command-line arguments.
 * @return 0 on success, 1 on error.
 *
 * The command-line arguments are:
 * - `<dim>`: Dimensionality of the problem.
 * - `<population_size>`: Size of the population.
 * - `<max_iter>`: Maximum number of iterations.
 * - `<delta_x>`: Tolerance for stopping criterion.
 * - `<crossover_rate>`: Crossover rate for DE.
 * - `<mutation_factor>`: Mutation factor for DE.
 * - `<function_names>`: Comma-separated list of function names, or 'all'.
 */
int main(int argc, char **argv)
{
  // Gathering input parameters

  if (argc < 8)
  {
    std::cerr << "Usage: " << argv[0]
              << " <dim> <population_size> <max_iter> <delta_x> <crossover_rate> <mutation_factor> <function_names>\n";
    std::cerr << "function_names: a comma-separated list of function names, or 'all'.\n";
    return 1;
  }

  MPI_Init(&argc, &argv);
  unsigned int dim = atoi(argv[1]);
  unsigned int population_size = atoi(argv[2]);
  unsigned int max_iter = atoi(argv[3]);
  double delta_x = atof(argv[4]);
  double crossover_rate = atof(argv[5]);
  double mutation_factor = atof(argv[6]);
  std::string functions_str = argv[7];
  int size;
  MPI_Comm_size(MPI_COMM_WORLD, &size);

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

  StopCriterion stop(max_iter, delta_x);

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  // Run the solver
  for (const auto &name : function_names)
  {
    auto it = factory.find(name);
    if (it == factory.end()) {
      if (rank == 0) {
        std::cerr << "Function " << name << " not found in factory.\n";
      }
      continue;
    }
    auto f_ptr = it->second(dim);
    OutputObject result = de_mpi(*f_ptr, stop, population_size, crossover_rate, mutation_factor);
    if (rank == 0)
    {
      result.terminal_info();
      result.output_to_file();
    }
  }

  MPI_Finalize();
  return 0;
}
