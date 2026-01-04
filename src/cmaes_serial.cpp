#include "interfaces.hpp"
#include "matrix.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <Eigen/Dense>
#include <format>
#include <iostream>

using mat = Eigen::MatrixXd;
using vec = Eigen::VectorXd;

/************************************************************************************************************************
 * 0. SUPPORT FUNCTIONS
 ************************************************************************************************************************/

// TODO: do this with lapack
void compute_eigenpairs(const int n, const mat &C, mat &D, mat &B){
    // TODO: if eigen is kept, profile this bit - how many times am I computing the eigendecomposition?
    Eigen::SelfAdjointEigenSolver<mat> eigensolver(C);
    
    B = eigensolver.eigenvectors();        
    D.diagonal() = eigensolver.eigenvalues();
    D = D.cwiseSqrt();

    return;
}

void sort_according_to_vec(mat& to_be_ord, const vec& v){
    vector<size_t> idx(v.size());
    iota(idx.begin(), idx.end(), 0);

    // sort indexes based on comparing values in v
    // using std::stable_sort instead of std::sort
    // to avoid unnecessary index re-orderings
    // when v contains elements of equal values 
    stable_sort(idx.begin(), idx.end(),
       [&v](size_t i1, size_t i2) {return v[i1] < v[i2];});

    mat tmp(to_be_ord);
    for (long int i = 0; i < v.size(); i++){
        to_be_ord.col(i) = tmp.col(idx[i]);
    }

    return;
}


OutputObject cmaes_serial(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    // ------------------------------
    // TODO: add constexpr/const/double/unsigned qualifiers
    // TODO: initialize things with transform/generate/algorithm
    // TODO: make for loops more C++
    // TODO: decide which kind of matrix representation is optimal
    // TODO: if I leave normal loops, at least I should use size_t
    // TODO: consider rowmajor/columnmajor ordering for performance, and also alignment issues
    // TODO: reimplement test functions with eigen datatypes
    // ------------------------------
    
    auto start_time = chrono::high_resolution_clock::now();
    
    /************************************************************************************************************************
     * 1. RANDOM OBJECTS
     ************************************************************************************************************************/
    
    random_device rd{};
    mt19937 rd_engine{rd()};
    normal_distribution norm{0.0, 1.0};
    uniform_real_distribution unif{f.domain.first, f.domain.second};

    // Standard normal generator
    auto norm_gen = [&rd_engine, &norm](){
        return norm(rd_engine);
    };

    // Uniform generator
    auto unif_gen = [&rd_engine, &unif](){
        return unif(rd_engine);
    };
    
    /************************************************************************************************************************
     * 2. CONSTANT VALUES/HYPERPARAMETERS
     ************************************************************************************************************************/
    
    // Self-variance
    double sigma = 0.5;

    // Number of points drawn per sampling round
    // int lambda = 4 + floor(3*log(d));
    int lambda = n_points;

    // Number of points considered per sampling round
    int mu = floor(lambda/2);

    // Points' weights (normalized)
    vec weights(mu);
    for (int i = 0; i < mu; i++){
        weights(i) = log(lambda/2 + 0.5) - log(i+1.);
    }

    weights /= weights.sum();

    // Variance - effective size of mu
    double mueff = 1./weights.squaredNorm();

    // Strategy parameter setting: adaptation
    // TODO: understand better what each of these do and separate and comment them
    double cc = (4. + mueff/d) / (d + 4. + 2*mueff/d);
    double cs = (mueff + 2.) / (d + mueff + 5.);
    double c1 = 2./(pow((d+1.3), 2) + mueff);
    double cmu = min(1-c1, 2*(mueff-2.+1./mueff)/(pow(d+2, 2) + 2*mueff/2));
    double damps = 1. + 2.*max(0., sqrt((mueff-1.)/(d+1.)) - 1.) + cs;
    double chiN = sqrt(d) * (1-1/(4*d) + 1/(21*pow(d, 2)));

    /************************************************************************************************************************
     * 3. VARIABLES
     ************************************************************************************************************************/

    // Temporary holder for whatever eigen variable I need to convert
    vector<double> tmpvec(d);

    // Random gaussian and input points
    mat arz(d, lambda);
    mat arx(d, lambda);
    mat arz_rel(d, mu);
    mat arx_rel(d, mu);

    // Random gaussian and input means
    vec zmean(d);
    vec xmean(d);
    
    // TODO: what is the best way of parallelizing this?
    generate(xmean.begin(), xmean.end(), unif_gen);    

    // Covariance matrix and decomposition matrices
    // TODO: is there a more efficient data structure than a vector of vectors?
    mat B(d, d);
    mat D(d, d);
    mat BD(d, d);
    mat C(d, d);
    mat C_adj(d, d);

    B.setIdentity();
    D.setIdentity();
    BD.setIdentity();
    C.setIdentity();

    // Covariance update matrices
    // TODO: is there a more efficient data structure than a vector of vectors?
    mat pc_pc(d, d);
    mat bdz_w_bdz(d, d);

    // Internal strategy parameters
    // TODO: understand better what each of these do and separate and comment them
    vec pc = vec::Zero(d);
    vec ps = vec::Zero(d);
    double eigeneval = 0.;
    double hsig = 0.;
    vec arfitness(lambda);
    double counteval = 0.;

    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos;
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;
    int iter = 0;

    chrono::duration<double> gen_time(0);
    chrono::duration<double> conv_time(0);
    chrono::duration<double> upd_time(0);
    chrono::duration<double> eig_time(0);
    chrono::duration<double> sort_time(0);
    chrono::duration<double> init_time = chrono::high_resolution_clock::now() - start_time;

    /************************************************************************************************************************
     * 4. INPUT SAMPLING AND FUNCTION EVALUATION
     ************************************************************************************************************************/
    while (iter == 0 || (iter > 0 && !stop.should_stop(iter, f.error(gbest_pos)))){
         /************************************************************************************************************************
         * DIAGNOSTICS
         ************************************************************************************************************************/
         /*If (iter % 100 == 0){
            cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
            cout << "xmean is: " << endl;
            for (int i = 0; i < d; i++){
                cout << xmean(i) << endl;
            }
            cout << "D is: " << endl;
            for (int i = 0; i < d; i++){
                cout << D(i, i) << endl;
            }
            cout << "B is: " << endl;
            for (int i = 0; i < d; i++){
                for (int j = 0; j < d; j++){
                    cout << B(i, j) << " ";
                }
                cout << endl;
            }
            cout << "sigma is: " << sigma << endl;
        }
    */

        // Updating B*D (it gets used multiple times in the next loop)
        BD = B * D;   

        auto gen_start = chrono::high_resolution_clock::now();
        
        // Sampling input points and evaluating them
        for (int k = 0; k < lambda; k++){
            generate(arz.col(k).begin(), arz.col(k).end(), norm_gen);
        }

        arx = sigma * BD * arz;
        arx.colwise() += xmean;

        for (int i = 0; i < lambda; i++){
            // TODO: eigen update
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, i);
            }
            arfitness(i) = f.value(tmpvec);
            counteval += 1;
        } 

        auto gen_end = chrono::high_resolution_clock::now();
        gen_time += gen_end - gen_start;

        auto sort_start = chrono::high_resolution_clock::now();

        // Sorting by fitness
        sort_according_to_vec(arz, arfitness);
        sort_according_to_vec(arx, arfitness);

        auto sort_end = chrono::high_resolution_clock::now();
        sort_time += sort_end - sort_start;

        arz_rel = arz(Eigen::all, Eigen::seqN(0, mu));
        arx_rel = arx(Eigen::all, Eigen::seqN(0, mu));

        auto conv_start = chrono::high_resolution_clock::now();

        if (iter < 30){
            //cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
            for (int i = 0; i < lambda; i++){
                // TODO: eigen update
                for (int j = 0; j < d; j++){
                    tmpvec[j] = arx(j, i);
                }
                //cout << f.value(tmpvec) << endl;
            }
        }

        auto conv_end = chrono::high_resolution_clock::now();
        conv_time += conv_end - conv_start;

        // Saving diagnostics
        // TODO: eigen update
        for (int j = 0; j < d; j++){
            tmpvec[j] = arx(j, 0);
        }
        history.emplace_back(f.error(tmpvec));
        if (gbest_val < best_possible || f.value(tmpvec) < gbest_val){
            gbest_pos = tmpvec;
            gbest_val = f.value(tmpvec);
        }

        /************************************************************************************************************************
        * 5. UPDATING MEANS, COVARIANCE AND STEP SIZE
        ************************************************************************************************************************/
        
        // Computing weighted means
        zmean = arz_rel * weights;
        xmean = arx_rel * weights;

        auto upd_start = chrono::high_resolution_clock::now();

        // Updating evolution paths
        ps = (1 - cs) * ps + (sqrt(cs * (2 - cs) * mueff)) * B * zmean;

        hsig  = ps.norm()/(sqrt(1 - pow((1 - cs), 2. * counteval / lambda)) * chiN) < 1.4 + 2/(d+1);

        pc = (1 - cc) * pc + hsig * (sqrt(cc * (2 - cc) * mueff)) * BD * zmean;

        // Preparing low-rank matrices for update of C
        pc_pc = pc * pc.transpose();
        bdz_w_bdz = BD * arz_rel * weights.asDiagonal() * arz_rel.transpose() * BD.transpose();

        // Updating covariance matrix C
        C = (1.-c1-cmu) * C + c1 * (pc_pc + (1.-hsig) * cc * (2.-cc) * C ) + cmu * bdz_w_bdz;

        // Updating step-size sigma
        sigma = sigma * exp((cs/damps) * (ps.norm()/chiN - 1));

        auto upd_end = chrono::high_resolution_clock::now();
        upd_time += upd_end - upd_start;

        // Enforcing symmetry of C for numerical stability 
        if (counteval - eigeneval > lambda / ((c1 + cmu) * 10 * d)){
            eigeneval = counteval;

            C_adj = C.selfadjointView<Eigen::Upper>();

            auto eig_start = chrono::high_resolution_clock::now();

            // Eigendecomposition of C (using self-adjoint view)
            compute_eigenpairs(d, C_adj, D, B);

            auto eig_end = chrono::high_resolution_clock::now();
            eig_time += eig_end - eig_start;

        }

        sort(arfitness.begin(), arfitness.end());

        if (gbest_val == arfitness.coeffRef(ceil(0.7 * lambda))){
            sigma = sigma * exp(0.2 + cs/damps);
            cout << "Warning: flat fitness, consider reformulating the objective" << endl;
        }

        // Updating iteration count
        iter += 1;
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

    cout << "Time percentages spent: " << endl;
    cout << "Generation: " << gen_time/elapsed  << endl;
    cout << "Eigendecomposition: " << eig_time/elapsed << endl;
    cout << "Conversion: " << conv_time/elapsed << endl;
    cout << "Matrix update: " << upd_time/elapsed << endl;
    cout << "Initialization: " << init_time/elapsed << endl;
    cout << "Sorting: " << sort_time/elapsed << endl;
    cout << "Total of this sections: " << (gen_time + eig_time + conv_time + upd_time + init_time + sort_time)/elapsed << endl;

    return out;
}