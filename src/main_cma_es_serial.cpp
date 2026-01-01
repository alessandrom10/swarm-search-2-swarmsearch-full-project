#include "interfaces.hpp"
#include "matrix.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <Eigen/Dense>
#include <lapack>

using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

extern "C" {
  void dtrevc_(
    const char* SIDE,   // 'R' = right eigenvectors
    const char* HOWMNY, // 'A' = all
    const int*  SELECT, // not used for HOWMNY='A'
    const int*  N,
    double*     T,
    const int*  LDT,
    double*     VL,
    const int*  LDVL,
    double*     VR,
    const int*  LDVR,
    const int*  MM,
    int*        M,
    double*     WORK,
    int*        INFO
  );
}

std::vector<std::vector<double>>
toStdVector2D(const Eigen::MatrixXd& M)
{
    std::vector<std::vector<double>> out(M.rows(),
                                         std::vector<double>(M.cols()));

    for (int i = 0; i < M.rows(); ++i)
        for (int j = 0; j < M.cols(); ++j)
            out[i][j] = M(i, j);

    return out;
}

pair<vector<double>, vector<vector<double>>> compute_eigenpairs(int n, vector<vector<double>> C){
    // Example upper triangular matrix
            Mat T(n, n);

            for (int i = 0; i < n; i++){
                for (int j = 0; j < n; j++){
                    T(i, j) = C[i][j];
                }
            }

            // Output: right eigenvectors
            Mat VR = Mat::Zero(n, n);

            char side   = 'R';   // right eigenvectors
            char howmny = 'A';   // all eigenvectors
            int  mm     = n;     // max number of eigenvectors
            int  m      = 0;     // number actually computed
            int  info   = 0;

            std::vector<double> work(3 * n);

            dtrevc_(
                &side,
                &howmny,
                nullptr,        // SELECT not referenced for 'A'
                &n,
                T.data(), &n,
                nullptr, &n,    // VL not used
                VR.data(), &n,
                &mm,
                &m,
                work.data(),
                &info
            );

            if (info != 0) {
                std::cerr << "DTREVC failed, INFO = " << info << "\n";
            }
            
            vector<double> eigvals(T.diagonal().transpose().data(), T.diagonal().transpose().data() + T.diagonal().transpose().size());            

            pair<vector<double>, vector<vector<double>>> ret_values{eigvals, toStdVector2D(VR)};

            return ret_values;
}
// Source - https://stackoverflow.com/a
// Posted by Timothy Shields, modified by community. See post 'Timeline' for change history
// Retrieved 2026-01-01, License - CC BY-SA 3.0

template <typename T>
std::vector<std::size_t> sort_permutation(
    const std::vector<T>& vec)
{
    std::vector<std::size_t> p(vec.size());
    std::iota(p.begin(), p.end(), 0);
    std::sort(p.begin(), p.end());
    return p;
}

// Source - https://stackoverflow.com/a
// Posted by Timothy Shields, modified by community. See post 'Timeline' for change history
// Retrieved 2026-01-01, License - CC BY-SA 3.0

template <typename T>
std::vector<T> apply_permutation(
    const std::vector<T>& vec,
    const std::vector<std::size_t>& p)
{
    std::vector<T> sorted_vec(vec.size());
    std::transform(p.begin(), p.end(), sorted_vec.begin(),
        [&](std::size_t i){ return vec[i]; });
    return sorted_vec;
}



struct CMAESHyperparameters {
    

};



OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    // ------------------------------
    // Initialization
    // TODO: add constexpr/const/double/unsigned qualifiers
    // TODO: initialize things with transform/generate/algorithm
    // TODO: make for loops more c++
    // TODO: decide which kind of matrix representation is optimal
    // ------------------------------
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Randomicity
    random_device rd{};
    mt19937 rd_engine{rd()};

    // TODO: optimize this
    vector <double> xmean(d);
    vector <double> zmean(d);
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
    for (int i = 0; i < mu; i++){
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
    vector<double> D_temp(d);
    vector<vector<double>> C(d, vector<double>(d));
    vector<vector<double>> pc_pc(d, vector<double>(d));
    vector<vector<double>> bdz_w_bdz(d, vector<double>(d));
    vector<vector<double>> bdz(d, vector<double>(mu));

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
    double hsig = 0.;
    double ps_norm = 0.;
    vector<double> arfitness(d);

    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos;
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;


    // Is it convenient to leave this as row-first?
    vector<vector<double>> arz(lambda, vector<double>(d));
    vector<vector<double>> arx(lambda, vector<double>(d));

    // Generation loop (probably the parallelizable part?)
    double counteval = 0;
    while (counteval < stopeval){
        // Updating B*D (it gets used multiple times in the next loop)
        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                BD[i][j] = 0.;
                for (int k = 0; k < d; j++){
                    BD[i][j] += B[i][k]*D[k][j];
                }
            }
        }
        
        // Sampling input points and evaluating them
        for (int k = 0; k < lambda; k++){
            generate(arz[k].begin(), arz[k].end(), norm_gen);
            for (int i = 0; i < d; i++){
                arx[k][i] = xmean[i] + sigma * (inner_product(begin(BD[i]), end(BD[i]), begin(arz[k]), 0.));
            }

            arfitness[k] = f.value(arx[k]);
            counteval += 1;
        }

        // Sorting by fitness
        auto permut = sort_permutation(arfitness);
        arx = apply_permutation(arx, permut);
        arz = apply_permutation(arx, permut);

        // Saving diagnostics
        history.emplace_back(f.value(arx[0]));
        if (gbest_val < best_possible || f.value(arx[0]) < gbest_val){
            gbest_pos = arx[0];
            gbest_val = f.value(arx[0]);
        }


        // Computing weighted means
        xmean = vector<double>(d, 0.);
        zmean = vector<double>(d, 0.);
        for (int i = 0; i < lambda; i++){
            auto scaled_prod = [i, &weights](double a, double b){return a + weights[i] * b;};

            transform(xmean.begin(), xmean.end(), arx[i].begin(), xmean.begin(), scaled_prod);
            transform(zmean.begin(), zmean.end(), arz[i].begin(), zmean.begin(), scaled_prod);
        }

        // Updating evolution paths
        for (int i = 0; i < d; i++){
            ps[i] = (1 - cs) * ps[i] + (sqrt(cs * (2 - cs) * mueff)) * inner_product(B[i].begin(), B[i].end(), zmean.begin(), 0.);
        } 

        ps_norm = sqrt(inner_product(ps.begin(), ps.end(), ps.begin(), 0.));
        hsig  = ps_norm/sqrt(1 - pow((1 - cs), 2 * counteval / lambda))/chiN < 1.4 + 2/(d+1);

        for (int i = 0; i < d; i++){
            pc[i] = (1 - cc) * pc[i] + hsig * (sqrt(cc * (2 - cc) * mueff)) * inner_product(BD[i].begin(), BD[i].end(), zmean.begin(), 0.);
        }

        // Creating low-rank matrices
        for (int i = 0; i < d; i++){
            for (int j = 0; j < mu; j++){
                bdz[i][j] = inner_product(BD[i].begin(), BD[i].end(), arz[j].begin(), 0.) * sqrt(weights[j]);
                }
            }

        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                pc_pc[i][j] = pc[i] * pc[j];
                bdz_w_bdz[i][j] = inner_product(bdz[i].begin(), bdz[i].end(), bdz[j].begin(), 0.0);
            }
        }

        // Updating covariance matrix C
        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                C[i][j] = (1 - c1- cmu) * C[i][j] + c1 * (pc_pc[i][j] + (1 - hsig) * cc * (2 - cc) * C[i][j] + cmu * bdz_w_bdz[i][j]);
            }
        }

        // Updating step-size sigma
        sigma = sigma * exp((cs/damps) * (ps_norm/chiN - 1));

        // Updating the the decomposition of C
        if (counteval - eigeneval > lambda / ((c1 + cmu) * 10 * d)){
            eigeneval = counteval;
            for (int i = 0; i < d; i++){
                for (int j = 0; j < d; j++){
                    if (j >= i){
                        if (j >= i + 1){
                            C[i][j] *= 2;
                        }
                    } else {
                        C[i][j] = 0.;
                    }
                }
            }

            // Eigendecomposition of C
            pair<vector<double>, vector<vector<double>>> eig_sol = compute_eigenpairs(d, C);
            for (int i = 0; i < d; i++){
                D[i][i] = sqrt(eig_sol.first[i]);
            }

            B = eig_sol.second;
        }

        // Breaking conditions
        if (gbest_val <= stopfitness) {
            break;
        }

        sort(arfitness.begin(), arfitness.end());

        if (gbest_val == arfitness[ceil(0.7 * lambda)]){
            sigma = sigma * exp(0.2 + cs/damps);
            cout << "Warning: flat fitness, consider reformulating the objective" << endl;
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
        counteval,                     ///< Number of iterations performed
        stop                      ///< Stop criterion used
    );
    return out;
}