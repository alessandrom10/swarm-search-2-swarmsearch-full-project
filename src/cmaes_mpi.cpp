#include "interfaces.hpp"
#include "matrix.hpp"
#include <random>
#include <chrono>
#include <algorithm>
#include <Eigen/Dense>
#include <format>
#include <iostream>
#include <mpi.h>
extern "C" int openblas_get_num_threads();
extern "C" void openblas_set_num_threads(int);

extern "C" {
  #include <lapacke.h>
};

using mat = Eigen::MatrixXd;
using vec = Eigen::VectorXd;

/************************************************************************************************************************
 * 0. SUPPORT FUNCTIONS AND MPI UTILITIES
 ************************************************************************************************************************/
// TODO: do this with lapack
// TODO MPI: should these functions change with parallelization?
void compute_eigenpairs_mpi(const int n, mat &C, mat &D, mat &B){
    // TODO: if eigen is kept, profile this bit - how many times am I computing the eigendecomposition?
    // Eigen::SelfAdjointEigenSolver<mat> eigensolver(C);
    vec evals(n);

    
    B = C;

    // Column-major LAPACK call 
    lapack_int info = LAPACKE_dsyevd(
        LAPACK_COL_MAJOR,
        'V',     // compute eigenvalues + eigenvectors
        'U',     // use upper triangle
        (lapack_int)n,
        B.data(),
        (lapack_int)n,
        evals.data()
    );
    
    // // // cout << "OpenBLAS threads = " << openblas_get_num_threads() << endl;

    
    // B = eigensolver.eigenvectors();       
    // Clamp eigenvalues to avoid sqrt of tiny negative values
    const double eps = 1e-20;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(evals[i]) || evals[i] < eps) evals[i] = eps;
    } 
    D.diagonal() = evals;
    D = D.cwiseSqrt();

    return;
}



void sort_according_to_vec_mpi(mat& to_be_ord, const vec& v){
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


OutputObject cmaes_mpi(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
    openblas_set_num_threads(1);

    // ------------------------------
    // TODO: add constexpr/const/double/unsigned qualifiers
    // TODO: initialize things with transform/generate/algorithm
    // TODO: make for loops more C++
    // TODO: decide which kind of matrix representation is optimal
    // TODO: if I leave normal loops, at least I should use size_t
    // TODO: consider rowmajor/columnmajor ordering for performance, and also alignment issues
    // TODO: reimplement test functions with eigen datatypes
    // TODO MPI: find a mechanism such that if rank 0 stops, then all other ranks stop as well
    // ------------------------------
    
    double start_time = MPI_Wtime();

    // MPI setup
    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Number of points drawn per sampling round
    //int lambda = 4 + floor(3*log(d));
    int lambda = n_points;


    // Number of points considered per sampling round
    int mu = floor(lambda/2);

    int my_lambda = floor(lambda/size);
    if (rank < lambda % size){
        my_lambda += 1;
    }

    // Number of points and displacements that rank 0 must consider for lambda
    vector<int> d_lambda_n_els(size);
    vector<int> d_lambda_displ(size);
    for (int i = 0; i < size; i++){
        d_lambda_n_els[i] = floor(lambda/size) * d;
        if (i < lambda % size){
            d_lambda_n_els[i] += d;
        }
        if (i > 0){
            d_lambda_displ[i] = d_lambda_displ[i-1] + d_lambda_n_els[i-1];
        } else {
            d_lambda_displ[0] = 0;
        }
    }

    vector<int> lambda_n_els(size);
    vector<int> lambda_displ(size);
    for (int i = 0; i < size; i++){
        lambda_n_els[i] = floor(lambda/size);
        if (i < lambda % size){
            lambda_n_els[i] += 1;
        }
        if (i > 0){
            lambda_displ[i] = lambda_displ[i-1] + lambda_n_els[i-1];
        } else {
            lambda_displ[0] = 0;
        }
    }

    // Number of dimensions considered per rank
    int my_d = floor(d/size);
    if (rank < d % size){
        my_d += 1;
    }

    // Number of points and displacements that rank 0 must consider for d
    vector<int> d_n_els(size);
    vector<int> d_displ(size);
    for (int i = 0; i < size; i++){
        d_n_els[i] = floor(d/size);
        if (i < d % size){
            d_n_els[i] += 1;
        }
        if (i > 0){
            d_displ[i] = d_displ[i-1] + d_n_els[i-1];
        } else {
            d_displ[0] = 0;
        }
    }

    // Number of mu vectors considered per rank
    int my_mu = floor(mu/size);
    if (rank < mu % size){
        my_mu += 1;
    }

    // Number of points and displacements that rank 0 must consider for mu
    vector<int> mu_n_els(size);
    vector<int> mu_displ(size);
    for (int i = 0; i < size; i++){
        mu_n_els[i] = floor(mu/size);
        if (i < mu % size){
            mu_n_els[i] += 1;
        }
        if (i > 0){
            mu_displ[i] = mu_displ[i-1] + mu_n_els[i-1];
        } else {
            mu_displ[0] = 0;
        }
    }

    
    
    /************************************************************************************************************************
     * 1. RANDOM OBJECTS
     ************************************************************************************************************************/
    
    // random_device rd{};
    mt19937 rd_engine{rank};
    mt19937 shared_engine{0};
    normal_distribution norm{0.0, 1.0};
    uniform_real_distribution unif{f.domain.first, f.domain.second};

    // Standard normal generator
    auto norm_gen = [&rd_engine, &norm](){
        return norm(rd_engine);
    };

    // Uniform generator
    auto unif_gen = [&shared_engine, &unif](){
        return unif(shared_engine);
    };

    /************************************************************************************************************************
     * 2. CONSTANT VALUES/HYPERPARAMETERS
     ************************************************************************************************************************/
    // Self-variance
    double sigma = 0.5;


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
    // MPI: these may be filled up only to a certain point
    mat arz;
    mat arx;
    mat arz_rel(d, mu);
    mat arx_rel;

    if (rank == 0){
        arz = mat::Zero(d, lambda);
        arx = mat::Zero(d, lambda);
        arx_rel = mat::Zero(d, mu);
    } else {
        arz = mat::Zero(d, my_lambda);
        arx = mat::Zero(d, my_lambda);
    }

    // Random gaussian and input means
    vec zmean(d);
    vec xmean(d);

    // TODO: what is the best way of parallelizing this?
    generate(xmean.begin(), xmean.end(), unif_gen);

    // Covariance matrix and decomposition matrices
    // TODO: is there a more efficient data structure than a vector of vectors?
    mat B(d, d);
    mat my_B(my_d, d);
    mat D(d, d);
    mat BD(d, d);
    mat my_BD(my_d, d);
    mat my_weights = weights(Eigen::seqN(mu_displ[rank], mu_n_els[rank]));
    mat C(d, d);
    mat C_adj(d, d);

    B.setIdentity();
    D.setIdentity();
    BD.setIdentity();
    C.setIdentity();

    // Covariance update matrices
    // TODO: is there a more efficient data structure than a vector of vectors?
    mat pc_pc(my_d, my_d);
    mat bdz_w_bdz(d, d);

    // Internal strategy parameters
    // TODO: understand better what each of these do and separate and comment them
    vec pc = vec::Zero(d);
    vec ps = vec::Zero(d);
    vec my_ps = vec::Zero(my_d);
    vec my_pc = vec::Zero(my_d);
    double eigeneval = 0.;
    double hsig = 0.;
    vec arfitness;
    if (rank == 0){
        arfitness = vec::Zero(lambda);
    } else {
        arfitness = vec::Zero(my_lambda);
    }
    double counteval = 0.;

    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos(d);
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;
    int iter = 0;

    double gen_time(0);
    double gen_start;
    double gen_end;
    double conv_time(0);
    double conv_start;
    double conv_end;
    double upd_time(0);
    double upd_start;
    double upd_end;
    double eig_time(0);
    double eig_start;
    double eig_end;
    double sort_time(0);
    double sort_start;
    double sort_end;
    double init_time = MPI_Wtime() - start_time;
    // int reached = 0;

    /************************************************************************************************************************
     * 4. INPUT SAMPLING AND FUNCTION EVALUATION
     ************************************************************************************************************************/
    while (iter == 0 || (iter > 0 && !stop.should_stop(iter, f.error(gbest_pos)))){
         /************************************************************************************************************************
         * DIAGNOSTICS
         ************************************************************************************************************************/
         /*if (iter < 10 && rank == 1){
            // // cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
            // // cout << "xmean is: " << endl;
            for (int i = 0; i < d; i++){
                // // cout << xmean(i) << endl;
            }
            // // cout << "D is: " << endl;
            for (int i = 0; i < d; i++){
                // // cout << D(i, i) << endl;
            }
            // // cout << "B is: " << endl;
            for (int i = 0; i < d; i++){
                for (int j = 0; j < d; j++){
                    // // cout << B(i, j) << " ";
                }
                // // cout << endl;
            }
            // // cout << "sigma is: " << sigma << endl;
        }
        */
        

        // Debugging
        // // // cout << "Rank " << rank << " reached " <<  reached << endl;
         // reached += 1;

        // Updating B*D (it gets used multiple times in the next loop)
        BD = B * D;   

        gen_start = MPI_Wtime();
        
        // Sampling input points and evaluating them
        for (int k = 0; k < my_lambda; k++){
            generate(arz.col(k).begin(), arz.col(k).end(), norm_gen);
        }

        arx = sigma * BD * arz;
        arx.colwise() += xmean;

        // Debugging
        // // // cout << "Rank " << rank << " reached " <<  reached << endl;
         // reached += 1;

        for (int i = 0; i < my_lambda; i++){
            // TODO: eigen update
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, i);
            }
            arfitness(i) = f.value(tmpvec);
        } 
        
        counteval += lambda; 

        // Debugging
        // // // cout << "Rank " << rank << " reached " <<  reached << endl;
         // reached += 1;

        // Aggregating results
        // TODO MPI: is rank 0 sending data to itself fine?
        MPI_Gatherv(arz.data(), d*my_lambda, MPI_DOUBLE, arz.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(arx.data(), d*my_lambda, MPI_DOUBLE, arx.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Gatherv(arfitness.data(), my_lambda, MPI_DOUBLE, arfitness.data(), lambda_n_els.data(), lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        gen_end = MPI_Wtime();
        gen_time += gen_end - gen_start;
        // Sorting by fitness
        if (rank == 0){
            sort_start = MPI_Wtime();

            sort_according_to_vec_mpi(arz, arfitness);
            sort_according_to_vec_mpi(arx, arfitness);

            // Debugging
            // // // cout << "Rank " << rank << " reached " <<  reached << endl;
             // reached += 1;


            conv_start = MPI_Wtime();

            // Debugging
            // // // cout << "Rank " << rank << " reached " <<  reached << endl;
             // reached += 1;

            /*
            if (iter < 30){
                // // cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
                for (int i = 0; i < lambda; i++){
                    // TODO: eigen update
                    for (int j = 0; j < d; j++){
                        tmpvec[j] = arx(j, i);
                    }
                    // // cout << f.value(tmpvec) << endl;
                }
            }
            */

            conv_end = MPI_Wtime();
            conv_time += conv_end - conv_start;

            // Saving diagnostics
            // TODO: eigen update
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, 0);
            }

            // Debugging
            // // // cout << "Rank " << rank << " reached " <<  reached << endl;
             // reached += 1;

            history.emplace_back(f.error(tmpvec));
            if (gbest_val < best_possible || f.value(tmpvec) < gbest_val){
                gbest_pos = tmpvec;
                gbest_val = f.value(tmpvec);
            }

        /************************************************************************************************************************
        * 5. UPDATING MEANS, COVARIANCE AND STEP SIZE
        ************************************************************************************************************************/
            arz_rel = arz(Eigen::all, Eigen::seqN(0, mu));
            arx_rel = arx(Eigen::all, Eigen::seqN(0, mu));
        
            // Computing weighted means
            zmean = arz_rel * weights;
            xmean = arx_rel * weights;
            
            /*
            if (iter % 100 == 0){
                // // cout << "Value of arx at " << iter << endl;
                for (int i = 0; i < mu; i++){
                    for (int j = 0; j < d; j++){
                        // // cout << arx_rel(j, i) << " ";
                    }

                    // // cout << endl;
                }
            }
            */
        }

        sort_end = MPI_Wtime();
        sort_time += sort_end - sort_start;
        // Debugging
        // // // cout << "Rank " << rank << " reached " <<  reached << endl;
         // reached += 1;
        upd_start = MPI_Wtime();

        MPI_Bcast(gbest_pos.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(zmean.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(xmean.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Debugging
        // // // cout << "Rank " << rank << " reached " <<  reached << endl;
         // reached += 1;
        
        // TODO MPI: actually divide this instead of totally sharing it
        MPI_Bcast(arz_rel.data(), d * mu, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // Parallelize by breaking rows of ps and pc, as well as columns of C, among threads.
        // Pay a lot of attention to the parallel construction of pc_pc and bdz_w_bdz.
        // Do this for lines 476 - 493 (included)
        // You should first calculate ps across ranks, then do an allgather, calculate hsig and pc in each eank, allgather them as well, and then 
        // Parallelize the calculation of pc_pc, bdz_w_bdz and C

        // Updating evolution paths
        my_ps = ps(Eigen::seqN(d_displ[rank], d_n_els[rank]));
        my_B = B(Eigen::seqN(d_displ[rank], d_n_els[rank]), Eigen::all);
        my_ps = (1 - cs) * my_ps + sqrt(cs * (2 - cs) * mueff) * my_B * zmean;

        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  1 << endl;
        int reached = 2;


        // // cout << "Rank " << rank << ": " << my_d << endl;
        // // cout << "Rank " << rank << ": " << d_n_els[rank] << endl;
        // // cout << "Rank " << rank << ": " << d_displ[rank] << endl;
        MPI_Allgatherv(my_ps.data(), my_d, MPI_DOUBLE, ps.data(), d_n_els.data(), d_displ.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        hsig  = ps.norm()/(sqrt(1 - pow((1 - cs), 2. * counteval / lambda)) * chiN) < 1.4 + 2/(d+1);

        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        reached += 1;

        my_BD = BD(Eigen::seqN(d_displ[rank], d_n_els[rank]), Eigen::all);
        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        reached += 1;
        // // cout << my_pc.rows() << endl;
        // // cout << d_n_els[0] << endl;
        // // cout << d_displ[0] << endl;
        // // cout << my_BD.cols() << endl;
        // // cout << zmean.rows() << endl;
        my_pc = (1 - cc) * my_pc + hsig * (sqrt(cc * (2 - cc) * mueff)) * my_BD * zmean;
        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        reached += 1;
        MPI_Allgatherv(my_pc.data(), my_d, MPI_DOUBLE, pc.data(), d_n_els.data(), d_displ.data(), MPI_DOUBLE, MPI_COMM_WORLD);

        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        reached += 1;

        // Preparing low-rank matrices for update of C
        mat my_arz_rel = arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank], mu_n_els[rank]));
        arz_rel = mat::Zero(d, mu);
        arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank], mu_n_els[rank])) = my_arz_rel;

        bdz_w_bdz = BD * arz_rel * weights.asDiagonal() * arz_rel.transpose() * BD.transpose();

        //Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        reached += 1;
        if (rank == 0){
            MPI_Reduce(MPI_IN_PLACE, bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        } else {
            MPI_Reduce(bdz_w_bdz.data(), bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        }

        // Updating covariance matrix C
        if (rank == 0){
            pc_pc = pc * pc.transpose();
            C = (1.+ c1 *(1.-hsig) * cc * (2.-cc)-c1-cmu) * C  +c1 *(pc_pc) + cmu * bdz_w_bdz;
        }

        if (rank == 0){
            // Updating step-size sigma
            sigma = sigma * exp((cs/damps) * (ps.norm()/chiN - 1));

            // Debugging
            // // // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;

            upd_end = MPI_Wtime();
            upd_time += upd_end - upd_start;

            // Enforcing symmetry of C for numerical stability 
            if (counteval - eigeneval > lambda / ((c1 + cmu) * 10 * d)){
                eigeneval = counteval;

                C_adj = C.selfadjointView<Eigen::Upper>();

                eig_start = MPI_Wtime();

                // Eigendecomposition of C (using self-adjoint view)
                compute_eigenpairs_mpi(d, C_adj, D, B);

            }
        }
        MPI_Bcast(B.data(), d*d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(D.data(), d*d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&sigma, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);


        eig_end = MPI_Wtime();
        eig_time += eig_end - eig_start;
        
        // TODO MPI: what should I do with this?
        /*
        sort(arfitness.begin(), arfitness.end());

        if (gbest_val == arfitness.coeffRef(ceil(0.7 * lambda))){
            sigma = sigma * exp(0.2 + cs/damps);
            // // // cout << "Warning: flat fitness, consider reformulating the objective" << endl;
        }
        */

        // Updating iteration count
        iter += 1;
    }
    
    /************************************************************************************************************************
     * 6. OUTPUT WRAPPING
     ************************************************************************************************************************/
    double end_time = MPI_Wtime();
    double elapsed = end_time - start_time;

    // Construct output structure
    OutputObject out(
        f.get_name(),             ///< Function name
        d,                        ///< Dimensionality
        lambda,                   ///< Number of particles
        gbest_pos,                ///< Best position found
        f.get_true_solution(),    ///< True (known) optimal solution
        gbest_val,                ///< Best fitness value
        history,                  ///< Convergence curve
        size,                        ///< Cores used (serial)
        elapsed,                  ///< Execution time [s]
        iter,                     ///< Number of iterations performed
        stop                      ///< Stop criterion used
    );

    if (rank == 0){
        cout << "Time percentages spent: " << endl;
        cout << "Generation: " << gen_time/elapsed  << endl;
        cout << "Eigendecomposition: " << eig_time/elapsed << endl;
        cout << "Conversion: " << conv_time/elapsed << endl;
        cout << "Matrix update: " << upd_time/elapsed << endl;
        cout << "Initialization: " << init_time/elapsed << endl;
        cout << "Sorting: " << sort_time/elapsed << endl;
        cout << "Total of this sections: " << (gen_time + eig_time + conv_time + upd_time + init_time + sort_time)/elapsed << endl;
    
    }

    return out;
}