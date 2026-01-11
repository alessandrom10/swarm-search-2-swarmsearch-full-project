/**
 * @file RealCodedGA_parallel.cpp
 * @brief Parallel implementation of the Real-Coded Genetic Algorithm (RCGA).
 *
 * This file contains the parallel implementation of the RCGA using MPI.
 * It includes functions for selection, crossover, and mutation, as well as the
 * main RCGA solver function.
 */

#include "RealCodedGA.hpp"
#include "interfaces.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <mpi.h>
#include <limits>

/**
 * @brief Helper function to get the best individual from a population.
 * @param population The population of individuals.
 * @return A constant reference to the best individual.
 */
const Individual& get_best_individual(const std::vector<Individual>& population) {
    return *std::min_element(population.begin(), population.end(), 
        [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });
}

/**
 * @brief Performs binary tournament selection.
 * @param population The population of individuals.
 * @param gen The random number generator.
 * @return The selected individual.
 */
Individual binaryTournamentSelection(const std::vector<Individual>& population, std::mt19937& gen) {
    std::uniform_int_distribution<> dis(0, population.size() - 1);
    int idx1 = dis(gen);
    int idx2 = dis(gen);
    return population[idx1].fitness < population[idx2].fitness ? population[idx1] : population[idx2];
}

/**
 * @brief Performs Simulated Binary Crossover (SBX).
 * @param parent1 The first parent.
 * @param parent2 The second parent.
 * @param eta_c The distribution index for crossover.
 * @param gen The random number generator.
 * @return A vector containing the two children.
 */
std::vector<Individual> simulatedBinaryCrossover(const Individual& parent1, const Individual& parent2, double eta_c, std::mt19937& gen) {
    std::uniform_real_distribution<> dis(0.0, 1.0);
    std::vector<double> child1_chrom = parent1.chromosome;
    std::vector<double> child2_chrom = parent2.chromosome;

    for (size_t i = 0; i < parent1.chromosome.size(); ++i) {
        if (dis(gen) < 0.5) { // Crossover probability per variable
            double u = dis(gen);
            double beta;
            if (u <= 0.5) {
                beta = std::pow(2.0 * u, 1.0 / (eta_c + 1.0));
            } else {
                beta = std::pow(1.0 / (2.0 * (1.0 - u)), 1.0 / (eta_c + 1.0));
            }

            child1_chrom[i] = 0.5 * ((1.0 + beta) * parent1.chromosome[i] + (1.0 - beta) * parent2.chromosome[i]);
            child2_chrom[i] = 0.5 * ((1.0 - beta) * parent1.chromosome[i] + (1.0 + beta) * parent2.chromosome[i]);
        }
    }
    return {Individual(child1_chrom), Individual(child2_chrom)};
}

/**
 * @brief Performs polynomial mutation.
 * @param individual The individual to mutate.
 * @param eta_m The distribution index for mutation.
 * @param domain The domain of the variables.
 * @param gen The random number generator.
 */
void polynomialMutation(Individual& individual, double eta_m, const std::pair<double, double>& domain, std::mt19937& gen) {
    std::uniform_real_distribution<> dis(0.0, 1.0);
    double mut_prob = 1.0 / individual.chromosome.size();

    for (size_t i = 0; i < individual.chromosome.size(); ++i) {
        if (dis(gen) < mut_prob) {
            double u = dis(gen);
            double delta;
            if (u < 0.5) {
                delta = std::pow(2.0 * u, 1.0 / (eta_m + 1.0)) - 1.0;
            } else {
                delta = 1.0 - std::pow(2.0 * (1.0 - u), 1.0 / (eta_m + 1.0));
            }

            double val = individual.chromosome[i];
            double lb = domain.first;
            double ub = domain.second;

            if (delta < 0) {
                val += delta * (val - lb);
            } else {
                val += delta * (ub - val);
            }

            // Clamp to bounds
            individual.chromosome[i] = std::max(lb, std::min(val, ub));
        }
    }
}

/**
 * @brief Main parallel RCGA solver function.
 * @param f The test function to optimize.
 * @param stop The stopping criterion.
 * @param eta_c The distribution index for crossover.
 * @param eta_m The distribution index for mutation.
 * @param population_size The total population size.
 * @param sync_interval The interval at which to synchronize the best individual.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject rcga_mpi(const TestFunction& f, const StopCriterion& stop, double eta_c, double eta_m, int population_size, int sync_interval) {
    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int local_pop_size = population_size / num_procs;
    int remainder = population_size % num_procs;
    if (rank < remainder) {
        local_pop_size++;
    }

    std::mt19937 gen(rank); // Seed with rank for different random numbers
    std::uniform_real_distribution<> dis(f.get_domain().first, f.get_domain().second);

    // Initialize sub-population
    std::vector<Individual> population(local_pop_size);
    for (int i = 0; i < local_pop_size; ++i) {
        std::vector<double> chrom(f.dim);
        for (unsigned int j = 0; j < f.dim; ++j) {
            chrom[j] = dis(gen);
        }
        population[i] = Individual(chrom);
        population[i].fitness = f.value(population[i].chromosome);
    }
    
    Individual local_best = get_best_individual(population);
    Individual global_best = local_best;

    std::vector<double> conv_history;
    int iter = 0;
    double start_time = MPI_Wtime();

    struct {
        double fitness;
        int rank;
    } local_min, global_min;

    while (true) {
        double current_error = f.error(global_best.chromosome);
        if (rank == 0) {
            conv_history.push_back(current_error);
        }

        // TODO: Stop condition is evaluated independently per rank; consider an
        // MPI-wide consensus to avoid divergent loop exits/deadlocks.
        if (stop.should_stop(iter, current_error)) {
            break;
        }

        // Selection
        std::vector<Individual> parents;
        for (int i = 0; i < local_pop_size; ++i) {
            parents.push_back(binaryTournamentSelection(population, gen));
        }
        
        // Crossover and mutation
        std::vector<Individual> offspring;
        offspring.reserve(local_pop_size);
        for (size_t i = 0; i < parents.size() / 2; ++i) {
            std::vector<Individual> children = simulatedBinaryCrossover(parents[2*i], parents[2*i+1], eta_c, gen);
            polynomialMutation(children[0], eta_m, f.get_domain(), gen);
            polynomialMutation(children[1], eta_m, f.get_domain(), gen);
            children[0].fitness = f.value(children[0].chromosome);
            children[1].fitness = f.value(children[1].chromosome);
            offspring.push_back(children[0]);
            offspring.push_back(children[1]);
        }
        
        // SURVIVAL ((mu + lambda) elitism)
        std::vector<Individual> combined_population = population;
        combined_population.insert(combined_population.end(), offspring.begin(), offspring.end());
        
        std::sort(combined_population.begin(), combined_population.end(), 
            [](const Individual& a, const Individual& b) {
                return a.fitness < b.fitness;
            });
        
        population.assign(combined_population.begin(), combined_population.begin() + local_pop_size);

        local_best = get_best_individual(population);

        // MPI syncronization
        if (iter > 0 && iter % sync_interval == 0) {
            local_min.fitness = local_best.fitness;
            local_min.rank = rank;

            MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

            std::vector<double> broadcast_chrom(f.dim);
            if (rank == global_min.rank) {
                broadcast_chrom = local_best.chromosome;
            }
            
            MPI_Bcast(broadcast_chrom.data(), f.dim, MPI_DOUBLE, global_min.rank, MPI_COMM_WORLD);

            if (global_best.chromosome != broadcast_chrom) {
                global_best.chromosome = broadcast_chrom;
                global_best.fitness = f.value(global_best.chromosome);
            }
        }
        
        iter++;
    }

    double end_time = MPI_Wtime();

    // Final global best reduction
    local_min.fitness = local_best.fitness;
    local_min.rank = rank;
    MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

    std::vector<double> final_best_chrom(f.dim);
    if (rank == global_min.rank) {
        final_best_chrom = local_best.chromosome;
    }

    MPI_Bcast(final_best_chrom.data(), f.dim, MPI_DOUBLE, global_min.rank, MPI_COMM_WORLD);
    double final_fitness = f.value(final_best_chrom);
    
    return OutputObject("rcga_mpi", f.function_name, f.dim, population_size, final_best_chrom, f.get_true_solution(),
                        final_fitness, conv_history, num_procs, end_time - start_time, iter, stop);
}
