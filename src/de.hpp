#ifndef DE_HPP
#define DE_HPP

#include "interfaces.hpp"
#include "RealCodedGA.hpp" // For Individual struct

/**
 * @brief Runs the Differential Evolution algorithm in serial.
 * @param f The test function to optimize.
 * @param stop The stop criterion.
 * @param population_size The size of the population.
 * @param crossover_rate The crossover rate.
 * @param mutation_factor The mutation factor.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject de_serial(
    const TestFunction& f,
    const StopCriterion& stop,
    int population_size,
    double crossover_rate = 0.9,
    double mutation_factor = 0.5
);

/**
 * @brief Runs the Differential Evolution algorithm in parallel using MPI.
 * @param f The test function to optimize.
 * @param stop The stop criterion.
 * @param population_size The size of the population.
 * @param crossover_rate The crossover rate.
 * @param mutation_factor The mutation factor.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject de_mpi(
    const TestFunction& f,
    const StopCriterion& stop,
    int population_size,
    double crossover_rate = 0.9,
    double mutation_factor = 0.5
);

#endif // DE_HPP
