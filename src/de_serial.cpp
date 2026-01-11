#include "de.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>
#include <chrono>

/**
 * @brief Helper function to get the best individual from the population.
 * @param population The population of individuals.
 * @return A constant reference to the best individual.
 */
const Individual& get_best_individual_de(const std::vector<Individual>& population) {
    return *std::min_element(population.begin(), population.end(), 
        [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });
}

/**
 * @brief Runs the Differential Evolution algorithm in serial.
 * @param f The test function to optimize.
 * @param stop The stop criterion.
 * @param population_size The size of the population.
 * @param crossover_rate The crossover rate.
 * @param mutation_factor The mutation factor.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject de_serial(const TestFunction& f, const StopCriterion& stop, int population_size, double crossover_rate, double mutation_factor) {
    std::mt19937 gen(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::uniform_real_distribution<> dis(f.get_domain().first, f.get_domain().second);
    std::uniform_real_distribution<> dis_crossover(0.0, 1.0);
    // TODO: DE requires population_size >= 4; add validation to avoid invalid
    // index selection or infinite loops below.
    std::uniform_int_distribution<> dis_agent(0, population_size - 1);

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
    
    Individual global_best = get_best_individual_de(population);

    std::vector<double> conv_history;
    int iter = 0;
    auto start_time = std::chrono::high_resolution_clock::now();

    while (true) {
        double current_error = f.error(global_best.chromosome);
        conv_history.push_back(current_error);

        if (stop.should_stop(iter, current_error)) {
            break;
        }

        std::vector<Individual> new_population = population;

        for (int i = 0; i < population_size; ++i) {
            int a, b, c;
            do { a = dis_agent(gen); } while (a == i);
            do { b = dis_agent(gen); } while (b == i || b == a);
            do { c = dis_agent(gen); } while (c == i || c == a || c == b);

            std::vector<double> mutant_vector = population[a].chromosome;
            for (unsigned int j = 0; j < f.dim; ++j) {
                mutant_vector[j] += mutation_factor * (population[b].chromosome[j] - population[c].chromosome[j]);
            }

            std::vector<double> trial_vector = population[i].chromosome;
            // TODO: This biases dimension selection when population_size is not
            // a multiple of f.dim; use a uniform_int_distribution over [0, f.dim-1].
            unsigned int j_rand = dis_agent(gen) % f.dim;

            for (unsigned int j = 0; j < f.dim; ++j) {
                if (dis_crossover(gen) < crossover_rate || j == j_rand) {
                    trial_vector[j] = mutant_vector[j];
                }
            }

            // Clamping to domain
            for (unsigned int j = 0; j < f.dim; ++j) {
                if (trial_vector[j] < f.get_domain().first) {
                    trial_vector[j] = f.get_domain().first;
                } else if (trial_vector[j] > f.get_domain().second) {
                    trial_vector[j] = f.get_domain().second;
                }
            }
            
            double trial_fitness = f.value(trial_vector);

            if (trial_fitness < population[i].fitness) {
                new_population[i].chromosome = trial_vector;
                new_population[i].fitness = trial_fitness;
            }
        }

        population = new_population;
        global_best = get_best_individual_de(population);
        iter++;
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed_time = end_time - start_time;

    return OutputObject("de_serial", f.function_name, f.dim, population_size, global_best.chromosome, f.get_true_solution(),
                        global_best.fitness, conv_history, 1, elapsed_time.count(), iter, stop);
}
