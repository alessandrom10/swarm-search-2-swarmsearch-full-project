#include "de.hpp"
#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>
#include <chrono>
#include <mpi.h>

/**
 * @brief Helper function to get the best individual from the population in a parallel environment.
 * @param population The population of individuals.
 * @return A constant reference to the best individual.
 */
const Individual& get_best_individual_de_mpi(const std::vector<Individual>& population) {
    return *std::min_element(population.begin(), population.end(), 
        [](const Individual& a, const Individual& b) {
            return a.fitness < b.fitness;
        });
}

/**
 * @brief Runs the Differential Evolution algorithm in parallel using MPI.
 * @param f The test function to optimize.
 * @param stop The stop criterion.
 * @param population_size The size of the population.
 * @param crossover_rate The crossover rate.
 * @param mutation_factor The mutation factor.
 * @return An OutputObject containing the results of the optimization.
 */
OutputObject de_mpi(const TestFunction& f, const StopCriterion& stop, int population_size, double crossover_rate, double mutation_factor) {
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    double start_time = MPI_Wtime();

    int local_n = population_size / size;
    int remainder = population_size % size;
    if (rank < remainder) {
        local_n++;
    }
    
    std::vector<int> recvcounts(size);
    std::vector<int> displs(size);
    int current_displ = 0;
    for (int i = 0; i < size; ++i) {
        recvcounts[i] = (population_size / size) * f.dim;
        if (i < remainder) {
            recvcounts[i] += f.dim;
        }
        displs[i] = current_displ;
        current_displ += recvcounts[i];
    }


    std::mt19937 gen(rank + std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::uniform_real_distribution<> dis(f.get_domain().first, f.get_domain().second);
    std::uniform_real_distribution<> dis_crossover(0.0, 1.0);
    // TODO: DE requires population_size >= 4; add validation to avoid invalid
    // index selection or infinite loops below.
    std::uniform_int_distribution<> dis_agent(0, population_size - 1);

    // Initialize population on rank 0
    std::vector<Individual> population(population_size);
    if (rank == 0) {
        for (int i = 0; i < population_size; ++i) {
            std::vector<double> chrom(f.dim);
            for (unsigned int j = 0; j < f.dim; ++j) {
                chrom[j] = dis(gen);
            }
            population[i] = Individual(chrom);
        }
    }
    
    std::vector<double> flat_population(population_size * f.dim);
    if(rank == 0) {
        for(int i = 0; i < population_size; ++i) {
            for(unsigned int j = 0; j < f.dim; ++j) {
                flat_population[i * f.dim + j] = population[i].chromosome[j];
            }
        }
    }

    MPI_Bcast(flat_population.data(), population_size * f.dim, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if(rank != 0) {
        for(int i = 0; i < population_size; ++i) {
            std::vector<double> chrom(f.dim);
            for(unsigned int j = 0; j < f.dim; ++j) {
                chrom[j] = flat_population[i * f.dim + j];
            }
            population[i] = Individual(chrom);
        }
    }
    
    int local_start = 0;
    for(int i=0; i<rank; ++i){
        local_start += (population_size/size) + (i<remainder);
    }

    for (int i = 0; i < local_n; ++i) {
        population[local_start + i].fitness = f.value(population[local_start + i].chromosome);
    }
    
    std::vector<double> local_fitnesses(local_n);
    for(int i=0; i<local_n; ++i){
        local_fitnesses[i] = population[local_start + i].fitness;
    }
    
    std::vector<double> all_fitnesses(population_size);

    std::vector<int> fitness_recvcounts(size);
    std::vector<int> fitness_displs(size);
    int current_fitness_displ = 0;
    for (int i = 0; i < size; ++i) {
        fitness_recvcounts[i] = (population_size / size);
        if (i < remainder) {
            fitness_recvcounts[i]++;
        }
        fitness_displs[i] = current_fitness_displ;
        current_fitness_displ += fitness_recvcounts[i];
    }
    
    MPI_Allgatherv(local_fitnesses.data(), local_n, MPI_DOUBLE, all_fitnesses.data(), fitness_recvcounts.data(), fitness_displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

    for(int i=0; i<population_size; ++i){
        population[i].fitness = all_fitnesses[i];
    }
    
    Individual global_best = get_best_individual_de_mpi(population);

    struct {
        double fitness;
        int rank;
    } local_best_info, global_best_info;

    local_best_info.fitness = global_best.fitness;
    local_best_info.rank = rank;

    MPI_Allreduce(&local_best_info, &global_best_info, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);
    
    // The root process for the broadcast is the one with the best individual
    int root_rank = global_best_info.rank;

    // The process with the best individual will use its chromosome, others create a placeholder
    std::vector<double> best_chromosome_buffer = (rank == root_rank) ? global_best.chromosome : std::vector<double>(f.dim);

    // All processes participate in the broadcast
    MPI_Bcast(best_chromosome_buffer.data(), f.dim, MPI_DOUBLE, root_rank, MPI_COMM_WORLD);

    // All processes now have the best chromosome and can update their global_best
    global_best = Individual(best_chromosome_buffer);
    global_best.fitness = global_best_info.fitness;

    std::vector<double> conv_history;
    int iter = 0;
    
    while (true) {
        int stop_signal = 0;
        if (rank == 0) {
            double current_error = f.error(global_best.chromosome);
            conv_history.push_back(current_error);
            if (stop.should_stop(iter, current_error)) {
                stop_signal = 1;
            }
        }

        MPI_Bcast(&stop_signal, 1, MPI_INT, 0, MPI_COMM_WORLD);

        if (stop_signal) {
            break;
        }

        for (int i = local_start; i < local_start + local_n; ++i) {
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

            for (unsigned int j = 0; j < f.dim; ++j) {
                if (trial_vector[j] < f.get_domain().first) {
                    trial_vector[j] = f.get_domain().first;
                } else if (trial_vector[j] > f.get_domain().second) {
                    trial_vector[j] = f.get_domain().second;
                }
            }
            
            double trial_fitness = f.value(trial_vector);

            if (trial_fitness < population[i].fitness) {
                population[i].chromosome = trial_vector;
                population[i].fitness = trial_fitness;
            }
        }

        for (int i = 0; i < local_n; ++i) {
             local_fitnesses[i] = population[local_start + i].fitness;
        }

        MPI_Allgatherv(local_fitnesses.data(), local_n, MPI_DOUBLE, all_fitnesses.data(), fitness_recvcounts.data(), fitness_displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);

        std::vector<double> local_flat_population(local_n * f.dim);
        for(int i = 0; i < local_n; ++i) {
            for(unsigned int j = 0; j < f.dim; ++j) {
                local_flat_population[i * f.dim + j] = population[local_start + i].chromosome[j];
            }
        }
        
        MPI_Allgatherv(local_flat_population.data(), local_n * f.dim, MPI_DOUBLE, flat_population.data(), recvcounts.data(), displs.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        
        for(int i = 0; i < population_size; ++i) {
            for(unsigned int j = 0; j < f.dim; ++j) {
                population[i].chromosome[j] = flat_population[i * f.dim + j];
            }
        }
        
        for(int i=0; i<population_size; ++i){
            population[i].fitness = all_fitnesses[i];
        }

        Individual local_best = get_best_individual_de_mpi(population);
        local_best_info.fitness = local_best.fitness;
        local_best_info.rank = rank;

        MPI_Allreduce(&local_best_info, &global_best_info, 1, MPI_DOUBLE_INT, MPI_MINLOC, MPI_COMM_WORLD);

        if (rank == global_best_info.rank) {
            global_best = local_best;
        }
        
        std::vector<double> best_chromosome_to_bcast = (rank == global_best_info.rank) ? global_best.chromosome : std::vector<double>(f.dim);
        MPI_Bcast(best_chromosome_to_bcast.data(), f.dim, MPI_DOUBLE, global_best_info.rank, MPI_COMM_WORLD);

        global_best = Individual(best_chromosome_to_bcast);
        global_best.fitness = global_best_info.fitness;

        iter++;
    }

    double end_time = MPI_Wtime();

    return OutputObject("de_mpi", f.function_name, f.dim, population_size, global_best.chromosome, f.get_true_solution(),
                        global_best.fitness, conv_history, size, end_time - start_time, iter, stop);
}
