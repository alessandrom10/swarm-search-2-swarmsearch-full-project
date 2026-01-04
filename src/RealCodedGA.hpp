#ifndef REAL_CODED_GA_HPP
#define REAL_CODED_GA_HPP

#include "interfaces.hpp"
#include <vector>
#include <random>

// Represents a single individual in the population
struct Individual {
    std::vector<double> chromosome;
    double fitness;

    Individual() : fitness(std::numeric_limits<double>::max()) {}
    Individual(const std::vector<double>& chrom) : chromosome(chrom), fitness(std::numeric_limits<double>::max()) {}
};

// Main function to run the Real-Coded Genetic Algorithm with MPI
OutputObject rcga_mpi(
    const TestFunction& f,
    const StopCriterion& stop,
    double eta_c,
    double eta_m,
    int population_size,
    int sync_interval
);

// Main function to run the Real-Coded Genetic Algorithm (Serial Version)
OutputObject rcga_serial(
    const TestFunction& f,
    const StopCriterion& stop,
    double eta_c,
    double eta_m,
    int population_size
);

#endif // REAL_CODED_GA_HPP
