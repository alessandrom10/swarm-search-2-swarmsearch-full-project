#include "interfaces.hpp"
#include "matrix.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <Eigen/Dense>

using Mat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

/************************************************************************************************************************
 * 0. SUPPORT FUNCTIONS
 ************************************************************************************************************************/

void eigenToStdRowMajor_fast(const Eigen::MatrixXd& M, vector<vector<double>> &out)
{
    for (int i = 0; i < M.rows(); ++i) {
        copy(M.row(i).data(),
                  M.row(i).data() + M.cols(),
                  out[i].begin());
    }
    return;
}

// TODO: do this with lapack
// TODO: maybe it is better to pass B and D directly?
void compute_eigenpairs(int n, vector<vector<double>> &C, vector<vector<double>> &D, vector<vector<double>> &B){
    Mat A(n, n);

    for (int i = 0; i < n; i++){
        for (int j = 0; j < n; j++){
            A(i, j) = C[i][j];
            }
        }
    
    // TODO: if eigen is kept, profile this bit - how many times am I computing the eigendecomposition?
    Eigen::SelfAdjointEigenSolver<Mat> eigensolver(A);
    
    eigenToStdRowMajor_fast(eigensolver.eigenvectors().transpose(), B);        
    for (int i = 0; i < n; i++){
        D[i][i] = eigensolver.eigenvalues().coeffRef(i);
    }

    return;
}

void sort_according_to_vec(vector<vector<double>>& to_be_ord, vector<double>& vec){
    vector<size_t> idx(vec.size());
    iota(idx.begin(), idx.end(), 0);

    // sort indexes based on comparing values in v
    // using std::stable_sort instead of std::sort
    // to avoid unnecessary index re-orderings
    // when v contains elements of equal values 
    stable_sort(idx.begin(), idx.end(),
       [&vec](size_t i1, size_t i2) {return vec[i1] < vec[i2];});

    vector<vector<double>> tmp(to_be_ord);
    for (size_t i = 0; i < to_be_ord.size(); i++){
        to_be_ord[i] = tmp[idx[i]];
    }

    return;
}


OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    // ------------------------------
    // TODO: add constexpr/const/double/unsigned qualifiers
    // TODO: initialize things with transform/generate/algorithm
    // TODO: make for loops more C++
    // TODO: decide which kind of matrix representation is optimal
    // TODO: decide whether to leave lambda or to use another one
    // TODO: if I leave normal loops, at least I should use size_t
    // ------------------------------
    
    auto start_time = chrono::high_resolution_clock::now();
    
    /************************************************************************************************************************
     * 1. RANDOM OBJECTS
     ************************************************************************************************************************/
    
    random_device rd{};
    mt19937 rd_engine{rd()};
    normal_distribution norm{0.0, 1.0};

    // Standard normal generator
    auto norm_gen = [&rd_engine, &norm](){
        return norm(rd_engine);
    };

    // TESTING RNG
    /*
    vector<double> rng_test(10000);
    vector<double> hist(8, 0);
    for (int i = 0; i < 10000; i++){
        rng_test[i] = norm_gen();
        cout <<  rng_test[i] << endl;

        // Histogram
        if (rng_test[i] < -3) {
            hist[0] += 1;
        } else if (rng_test[i] >= -3 && rng_test[i] < -2){
            hist[1] += 1;
        }  else if (rng_test[i] >= -2 && rng_test[i] < -1){
            hist[2] += 1;
        } else if (rng_test[i] >= -1 && rng_test[i] < 0){
            hist[3] += 1;
        } else if (rng_test[i] >= 0 && rng_test[i] < 1){
            hist[4] += 1;
        } else if (rng_test[i] >= 1 && rng_test[i] < 2){
            hist[5] += 1;
        }
         else if (rng_test[i] >= 2 && rng_test[i] < 3){
            hist[5] += 1;
        } else if (rng_test[i] >3){
            hist[7] += 1;
        }
    }

    for (int i = 0; i < 8; i++){
        for (int j = 0; j < ceil(hist[i] / 500); j++){
            cout << "-" ;
        }
        cout << endl;
    }
    */
    
    /************************************************************************************************************************
     * 2. CONSTANT VALUES/HYPERPARAMETERS
     ************************************************************************************************************************/
    
    // Self-variance
    double sigma = 0.5;

    // Number of points drawn per sampling round
    // There is a suggested fixed value of this, although I currently take it
    // from program inputs
    int lambda = 4 + floor(3*log(d));
    //int lambda = n_points;

    // Number of points considered per sampling round
    double mu = floor(lambda/2);

    // Points' weights (normalized)
    vector<double> weights;
    for (int i = 0; i < mu; i++){
        weights.emplace_back(log(mu + 0.5) - log(i+1.));
    }
    double sum_weights = 0.;
    double sum_weights_sq = 0.;
    for (int i = 0; i < mu; i++){
        sum_weights += weights[i];
        sum_weights_sq += pow(weights[i], 2);
    }

    for (int i = 0; i < mu; i++){
        weights[i] /= sum_weights;
    }

    // Variance - effective size of mu
    double mueff = pow(sum_weights, 2)/sum_weights_sq;

    // Strategy parameter setting: adaptation
    // TODO: understand better what each of these do and separate and comment them
    double cc = (4. + mueff/d) / (d + 4. + 2*mueff/d);
    double cs = (mueff + 2.) / (d + mueff + 5.);
    double c1 = 2./(pow((d+1.3), 2) + mueff);
    double cmu = min(1-c1, 2*(mueff-2.+1./mueff));
    double damps = 1. + 2.*max(0., (sqrt((mueff-1.)/(d+1.)) - 1.)) + cs;
    double chiN = sqrt(d) * (1-1/(4*d) + 1/(21*pow(d, 2)));

    /************************************************************************************************************************
     * 3. VARIABLES
     ************************************************************************************************************************/

    // Random gaussian and input points
    // Is it convenient to leave this as row-first?
    vector<vector<double>> arz(lambda, vector<double>(d));
    vector<vector<double>> arx(lambda, vector<double>(d));

    // Random gaussian and input means
    // TODO: optimize this
    vector <double> zmean(d);
    vector <double> xmean(d);
    
    // TODO: what is the best way of parallelizing this?
    generate(xmean.begin(), xmean.end(), norm_gen);    

    // Covariance matrix and decomposition matrices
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

    // Covariance update matrices
    // TODO: is there a more efficient data structure than a vector of vectors?
    vector<vector<double>> pc_pc(d, vector<double>(d));
    vector<vector<double>> bdz_w_bdz(d, vector<double>(d));
    vector<vector<double>> bdz_w_s(d, vector<double>(mu));

    // Internal strategy parameters
    // TODO: understand better what each of these do and separate and comment them
    vector<double> pc(d, 0.);
    vector<double> ps(d, 0.);
    double eigeneval = 0.;
    double hsig = 0.;
    double ps_norm = 0.;
    vector<double> arfitness(lambda);
    double counteval = 0.;

    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos;
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;
    int iter = 0;

    /************************************************************************************************************************
     * 4. INPUT SAMPLING AND FUNCTION EVALUATION
     ************************************************************************************************************************/
    while (iter == 0 || (iter > 0 && !stop.should_stop(iter, f.error(gbest_pos)))){
        iter += 1;

        // Updating B*D (it gets used multiple times in the next loop)
        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                BD[i][j] = 0.;
                for (int k = 0; k < d; k++){
                    BD[i][j] += B[i][k]*D[k][j];
                }
            }
        }
        
        // Sampling input points and evaluating them
        for (int k = 0; k < lambda; k++){
            generate(arz[k].begin(), arz[k].end(), norm_gen);
            for (int i = 0; i < d; i++){
                arx[k][i] = xmean[i] + sigma * inner_product(BD[i].begin(), BD[i].end(), begin(arz[k]), 0.);
            }

            arfitness[k] = f.value(arx[k]);
            counteval += 1;
        }

        // Sorting by fitness
        sort_according_to_vec(arz, arfitness);
        sort_according_to_vec(arx, arfitness);

        if (iter < 10){
            cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
            for (int i = 0; i < lambda; i++){
                cout << f.value(arx[i]) << endl;
            }
        }

        // Saving diagnostics
        history.emplace_back(f.error(arx[0]));
        if (gbest_val < best_possible || f.value(arx[0]) < gbest_val){
            gbest_pos = arx[0];
            gbest_val = f.value(arx[0]);
        }

        /************************************************************************************************************************
        * 5. UPDATING MEANS, COVARIANCE AND STEP SIZE
        ************************************************************************************************************************/
        
        // Computing weighted means
        xmean = vector<double>(d, 0.);
        zmean = vector<double>(d, 0.);
        for (int i = 0; i < mu; i++){
            auto scaled_prod = [i, &weights](double a, double b){return a + weights[i] * b;};

            transform(xmean.begin(), xmean.end(), arx[i].begin(), xmean.begin(), scaled_prod);
            transform(zmean.begin(), zmean.end(), arz[i].begin(), zmean.begin(), scaled_prod);
        }

        // Updating evolution paths
        for (int i = 0; i < d; i++){
            ps[i] = (1 - cs) * ps[i] + (sqrt(cs * (2 - cs) * mueff)) * inner_product(B[i].begin(), B[i].end(), zmean.begin(), 0.);
        } 

        ps_norm = sqrt(inner_product(ps.begin(), ps.end(), ps.begin(), 0.));
        hsig  = ps_norm/(sqrt(1 - pow((1 - cs), 2. * counteval / lambda)) * chiN) < 1.4 + 2/(d+1);

        for (int i = 0; i < d; i++){
            pc[i] = (1 - cc) * pc[i] + hsig * (sqrt(cc * (2 - cc) * mueff)) * inner_product(BD[i].begin(), BD[i].end(), zmean.begin(), 0.);
        }

        // Creating low-rank matrices for covariance update
        for (int i = 0; i < d; i++){
            for (int j = 0; j < mu; j++){
                bdz_w_s[i][j] = inner_product(BD[i].begin(), BD[i].end(), arz[j].begin(), 0.) * sqrt(weights[j]);
                }
            }

        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                pc_pc[i][j] = pc[i] * pc[j];
                bdz_w_bdz[i][j] = inner_product(bdz_w_s[i].begin(), bdz_w_s[i].end(), bdz_w_s[j].begin(), 0.0);
            }
        }

        // Updating covariance matrix C
        for (int i = 0; i < d; i++){
            for (int j = 0; j < d; j++){
                C[i][j] = (1.-c1-cmu) * C[i][j] + c1 * (pc_pc[i][j] + (1.-hsig) * cc * (2.-cc) * C[i][j] + cmu * bdz_w_bdz[i][j]);
            }
        }

        // Updating step-size sigma
        sigma = sigma * exp((cs/damps) * (ps_norm/chiN - 1));

        // Enforcing symmetry of C for numerical stability 
        if (counteval - eigeneval > lambda / ((counteval + cmu) * 10 * d)){
            eigeneval = counteval;
            for (int i = 1; i < d; i++){
                for (int j = 0; j < i; j++){
                    C[i][j] = C[(d-1) - i][(d-1) - j];
                }
            }

            // Eigendecomposition of C
            compute_eigenpairs(d, C, D, B);
        }

        sort(arfitness.begin(), arfitness.end());

        if (gbest_val == arfitness[ceil(0.7 * lambda)]){
            sigma = sigma * exp(0.2 + cs/damps);
            cout << "Warning: flat fitness, consider reformulating the objective" << endl;
        }

    }
    
    /************************************************************************************************************************
     * 6. OUTPUT WRAPPING
     ************************************************************************************************************************/
    
     auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double> elapsed = end_time - start_time;

    // Construct output structure
    OutputObject out(
        f.get_name(),             ///< Function name
        d,                        ///< Dimensionality
        lambda,                   ///< Number of particles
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