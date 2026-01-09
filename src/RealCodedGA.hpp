/**
 * @file RealCodedGA.hpp
 * @brief Defines the structures and function prototypes for the Real-Coded Genetic Algorithm (RCGA).
 */
#ifndef REAL_CODED_GA_HPP
#define REAL_CODED_GA_HPP

#include "interfaces.hpp"
#include <vector>
#include <random>
#include <limits>


/**
 * @struct Individual
 * @brief Represents a single individual in the genetic algorithm population.
 *
 * Each individual has a chromosome, which is a vector of real-valued genes,
 * and a corresponding fitness value.
 */
struct Individual {
    std::vector<double> chromosome; ///< The vector of real-valued genes.
    double fitness;                 ///< The fitness value of the individual.

    /**
     * @brief Default constructor. Initializes fitness to a very high value.
     */
    Individual() : fitness(std::numeric_limits<double>::max()) {}

    /**
     * @brief Constructor with a given chromosome.
     * @param chrom The chromosome (vector of genes) for the individual.
     */
    Individual(const std::vector<double>& chrom) : chromosome(chrom), fitness(std::numeric_limits<double>::max()) {}
};

/**
 * @brief Executes the Real-Coded Genetic Algorithm using MPI for parallelization.
 * @param f The test function to be optimized.
 * @param stop The stopping criterion for the algorithm.
 * @param eta_c The distribution index for Simulated Binary Crossover (SBX).
 * @param eta_m The distribution index for Polynomial Mutation.
 * @param population_size The number of individuals in the population.
 * @param sync_interval The interval (in generations) at which islands exchange individuals.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject rcga_mpi(
    const TestFunction& f,
    const StopCriterion& stop,
    double eta_c,
    double eta_m,
    int population_size,
    int sync_interval
);

/**
 * @brief Executes the serial version of the Real-Coded Genetic Algorithm.
 * @param f The test function to be optimized.
 * @param stop The stopping criterion for the algorithm.
 * @param eta_c The distribution index for Simulated Binary Crossover (SBX).
 * @param eta_m The distribution index for Polynomial Mutation.
 * @param population_size The number of individuals in the population.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject rcga_serial(
    const TestFunction& f,
    const StopCriterion& stop,
    double eta_c,
    double eta_m,
    int population_size
);

#endif // REAL_CODED_GA_HPP