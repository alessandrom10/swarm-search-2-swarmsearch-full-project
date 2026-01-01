#include "interfaces.hpp"
#include <random>
#include <chrono>
#include <algorithm>

struct CMAESHyperparameters {
    

};



OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    // ------------------------------
    // Initialization
    // TODO: add constexpr/const/double/unsigned qualifiers
    // TODO: initialize things with transform/generate/algorithm
    // ------------------------------
    // Randomicity
    random_device rd{};
    mt19937 rd_engine{rd()};

    // TODO: optimize this
    vector <double> xmean(d);
    normal_distribution norm{0.0, 1.0};

    auto norm_gen = [&rd_engine, &norm](){
        return norm(rd_engine);
    };

    // TODO: what is the best way of parallelizing this?
    generate(xmean.begin(), xmean.end(), norm_gen);

    double sigma = 0.5;
    double stopfitness = 1e-10;
    double stopeval = 1e3*d*d;

    // Strategy parameter setting: selection
    int lambda = 4 + floor(3*log(d));
    double mu = lambda/2;

    // Setting weights

    vector<double> weights;
    for (int i = 0; i < d; i++){
        weights.emplace_back(log(mu + 1/2) - log(i+1));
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
    vector<double> pc(d, 0.);
    vector<double> ps(d, 1.);

    // TODO: is there a more efficient data structure than a vector of vectors?
    vector<vector<double>> B(d, vector<double>(d));
    vector<vector<double>> D(d, vector<double>(d));
    vector<vector<double>> BD(d, vector<double>(d));
    vector<vector<double>> C(d, vector<double>(d));
    for (int i = 0; i < d; i++){
        for (int j = 0; j < d; j++){
            if (i == j){
                B[i][j] = 1.;
                D[i][j] = 1.;
                BD[i][j] = 1.;
                C[i][j] = 1.;
            } else {
                B[i][j] = 0.;
                D[i][j] = 0.;
                BD[i][j] = 0.;
                C[i][j] = 0.;
            }
        }
    }
    double eigeneval = 0;
    double chiN = sqrt(d) * (1-1/(4*d) + 1/(21*pow(d, 2)));
    vector<vector<double>> B(d, vector<double>(d));
    vector<vector<double>> D(d, vector<double>(d));

    // Is it convenient to leave this as row-first?
    vector<vector<double>> arz(lambda, vector<double>(d));
    vector<vector<double>> arx(lambda, vector<double>(d));

    // Generation loop (probably the parallelizable part?)
    double counteval = 0;
    while (counteval < stopeval){
        // Updating B*D (it gets used multiple times in the next loop)
        for (int i = 0; i < )

        for (int k = 0; k < lambda; k++){
            generate(arz[k].begin(), arz[k].end(), norm_gen);
            for (int i = 0; i < d; i++){
                arx[k][i] = xmean[i] + sigma * (inner_product(begin(B[k]), end(B[k]), begin(D[k]), 0.)*[k][i])
            }
        }

    }


    // ------------------------------
    // Wrap-up phase
    // ------------------------------
    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end_time - start_time;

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