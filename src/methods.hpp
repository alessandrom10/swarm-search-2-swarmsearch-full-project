/**
 * @file methods.hpp
 * @brief Contains function method interfaces.
 */

#ifndef METHODS_HPP
#define METHODS_HPP
#include "interfaces.hpp"
#include <vector>

OutputObject pso_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points);
OutputObject pso_mpi(const TestFunction &f, int d, const StopCriterion &stop, int n_points);
OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points);
OutputObject cmaes_mpi(const TestFunction& f, int d, const StopCriterion& stop, int n_points, int cmaes_v);

OutputObject rcga_serial(const TestFunction& f, const StopCriterion& stop, double eta_c, double eta_m, int population_size);
OutputObject rcga_mpi(const TestFunction& f, const StopCriterion& stop, double eta_c, double eta_m, int population_size, int sync_interval);

OutputObject de_serial(const TestFunction& f, const StopCriterion& stop, int population_size, double crossover_rate, double mutation_factor);
OutputObject de_mpi(const TestFunction& f, const StopCriterion& stop, int population_size, double crossover_rate, double mutation_factor);


#endif