#include "interfaces.hpp"
#include <random>
#include <chrono>

struct CMAESHyperparameters {
    

};



OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    // ------------------------------
    // Initialization
    // TODO: add constexpr/const/double/unsigned qualifiers
    // ------------------------------
    // Randomicity
    std::random_device rd{};
    std::mt19937 gen{rd()};

    // TODO: optimize this
    vector <double> xmean;
    std::normal_distribution norm{0.0, 1.0};

    for (int i = 0; i < d; i++){
        xmean.push_back(norm(gen));
    }

    double sigma = 0.5;
    double stopfitness = 1e-10;
    double stopeval = 1e3*d*d;

    // Strategy parameter setting: selection
    int lambda = 4 + floor(3*log(d));
    double mu = lambda/2;

    // Setting weights
    vector<double> weights;
    for (int i = 0; i < d; i++){
        weights.push_back(log(mu + 1/2) - log(i+1));
    }
    mu = floor(mu);

    // Normalizing weights
    double sum_weights = 0.;
    double sum_weights_sq = 0.;
    for (int i = 0; i < d; i++){
        sum_weights += weights[i];
        sum_weights_sq += pow(weights[i], 2);
    }

    for (int i = 0; i < d; i++){
        weights[i] /= sum_weights;
    }

    double mueff = pow(sum_weights, 2)/sum_weights_sq;

    // Strategy parameter setting: adaptation
    double cc = (4. + mueff/d) / (d + 4. + 2*mueff/d);
    double cs = (mueff + 2.) / (d + mueff + 5.);
    double c1 = 2/(pow((d+1.3), 2) + mueff);
    double cmu = min(1-c1, 2*(mueff-2+1/mueff));
    double damps = 1 + 2*max(0., (sqrt((mueff-1)/(d+1)) - 1)) + cs;

    // Internal strategy parameters and constants
    vector<double> zeros(d, 0.);



    // ------------------------------
    // Wrap-up phase
    // ------------------------------
    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end_time - start_time;

    // Construct output structure
    OutputObject out(
        f.get_name(),             ///< Function name
        d,                        ///< Dimensionality
        n_points,                 ///< Number of particles
        gbest_pos,                ///< Best position found
        f.get_true_solution(),    ///< True (known) optimal solution
        gbest_val,                ///< Best fitness value
        history,                  ///< Convergence curve
        1,                        ///< Cores used (serial)
        elapsed.count(),          ///< Execution time [s]
        iter,                     ///< Number of iterations performed
        stop                      ///< Stop criterion used
    );
    return out;
}