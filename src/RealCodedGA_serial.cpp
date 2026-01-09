/**
 * @file RealCodedGA_serial.cpp
 * @brief Implements the serial version of the Real-Coded Genetic Algorithm (RCGA).
 */

#include "RealCodedGA.hpp"
#include "interfaces.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>
#include <chrono>

/**
 * @brief Finds and returns the best individual from a population based on fitness.
 * @param population The population of individuals.
 * @return A constant reference to the individual with the lowest (best) fitness.
 */
const Individual& get_best_individual(const std::vector<Individual>& population) {
    return *std::min_element(population.begin(), population.end(), 
        [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });
}

/**
 * @brief Performs binary tournament selection to choose a parent from the population.
 * @param population The current population of individuals.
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
 * @brief Performs Simulated Binary Crossover (SBX) on two parent individuals.
 * @param parent1 The first parent.
 * @param parent2 The second parent.
 * @param eta_c The distribution index for crossover. A higher value leads to children closer to the parents.
 * @param gen The random number generator.
 * @return A vector containing two new individuals (children).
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
 * @brief Applies polynomial mutation to an individual's chromosome.
 * @param individual The individual to be mutated.
 * @param eta_m The distribution index for mutation. A higher value leads to a smaller perturbation.
 * @param domain The valid range [min, max] for the genes.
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
 * @brief Executes the serial version of the Real-Coded Genetic Algorithm.
 *
 * This function orchestrates the main GA loop, including initialization,
 * selection, crossover, mutation, and survival, until the stopping criterion is met.
 *
 * @param f The test function to be optimized.
 * @param stop The stopping criterion for the algorithm.
 * @param eta_c The distribution index for Simulated Binary Crossover (SBX).
 * @param eta_m The distribution index for Polynomial Mutation.
 * @param population_size The number of individuals in the population.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject rcga_serial(const TestFunction& f, const StopCriterion& stop, double eta_c, double eta_m, int population_size) {
    // Initialize random number generator
    std::mt19937 gen(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::uniform_real_distribution<> dis(f.get_domain().first, f.get_domain().second);

    // Initialize population
    std::vector<Individual> population(population_size);
    for (int i = 0; i < population_size; ++i) {
        std::vector<double> chrom(f.dim);
        for (unsigned int j = 0; j < f.dim; ++j) {
            chrom[j] = dis(gen);
        }
        population[i] = Individual(chrom);
        population[i].fitness = f.value(population[i].chromosome);
    }
    
    Individual global_best = get_best_individual(population);

    std::vector<double> conv_history;
    int iter = 0;
    auto start_time = std::chrono::high_resolution_clock::now();

    while (true) {
        double current_error = f.error(global_best.chromosome);
        conv_history.push_back(current_error);

        // Check for termination
        if (stop.should_stop(iter, current_error)) {
            break;
        }

        // --- Evolution Step ---

        // 1. SELECTION: Choose parents for the next generation
        std::vector<Individual> parents;
        parents.reserve(population_size);
        for (int i = 0; i < population_size; ++i) {
            parents.push_back(binaryTournamentSelection(population, gen));
        }
        
        // 2. CROSSOVER & MUTATION: Create offspring
        std::vector<Individual> offspring;
        offspring.reserve(population_size);
        for (int i = 0; i < population_size; i += 2) {
            // Ensure we have a pair of parents
            if (i + 1 >= parents.size()) break;

            std::vector<Individual> children = simulatedBinaryCrossover(parents[i], parents[i+1], eta_c, gen);
            polynomialMutation(children[0], eta_m, f.get_domain(), gen);
            polynomialMutation(children[1], eta_m, f.get_domain(), gen);
            
            children[0].fitness = f.value(children[0].chromosome);
            children[1].fitness = f.value(children[1].chromosome);
            
            offspring.push_back(children[0]);
            offspring.push_back(children[1]);
        }
        
        // 3. SURVIVAL: (μ + λ) elitism strategy
        std::vector<Individual> combined_population = population;
        combined_population.insert(combined_population.end(), offspring.begin(), offspring.end());
        
        std::sort(combined_population.begin(), combined_population.end(), 
            [](const Individual& a, const Individual& b) {
                return a.fitness < b.fitness;
            });
        
        // The new population is the best `population_size` individuals
        population.assign(combined_population.begin(), combined_population.begin() + population_size);

        // Update the global best individual found so far
        global_best = get_best_individual(population);

        iter++;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_time = end_time - start_time;

    // Return results
    return OutputObject("rcga_serial", f.function_name, f.dim, population_size, global_best.chromosome, f.get_true_solution(),
                        global_best.fitness, conv_history, 1, elapsed_time.count(), iter, stop);
}