#include "interfaces.hpp"
#include "matrix.hpp"
#include <random>
#include <algorithm>
#include <Eigen/Dense>
#include <iostream>
#include "support_cmaes.hpp"
#include <mpi.h>

extern "C" void openblas_set_num_threads(int);

/************************************************************************************************************************
 * 0. PARALLEL UTILITIES AND RANK DATA ASSIGNMENT
 ************************************************************************************************************************/
OutputObject cmaes_mpi_1(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {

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
    
    // Tracking total time
    double start_time = MPI_Wtime();

    // MPI setup
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // OpenBlas setup
    openblas_set_num_threads(size);

    // Number of dimensions considered per rank
    int my_d = floor(d/size);
    if (rank < d % size){
        my_d += 1;
    }

    // Assigned coordinates per rank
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

    // Number of points drawn per sampling round:
    // They can be automatically or manually chosen (taken from user)
    //int lambda = 4 + floor(3*log(d));
    int lambda = n_points;

    int my_lambda = floor(lambda/size);
    if (rank < lambda % size){
        my_lambda += 1;
    }

    // Assigned points per rank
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

    // Assigned point coordinates per rank
    vector<int> d_lambda_n_els(size);
    vector<int> d_lambda_displ(size);
    for (int i = 0; i < size; i++){
        d_lambda_n_els[i] = 3 * floor(lambda/size) * d;
        if (i < lambda % size){
            d_lambda_n_els[i] += 3 * d;
        }
        if (i > 0){
            d_lambda_displ[i] = d_lambda_displ[i-1] + d_lambda_n_els[i-1];
        } else {
            d_lambda_displ[0] = 0;
        }
    }

    // Number of points actually considered per sampling round
    int mu = floor(lambda/2);

    // Number of actually considered points per rank
    int my_mu = floor(mu/size);
    if (rank < mu % size){
        my_mu += 1;
    }

    // Assigned consdiered points per rank
    vector<int> mu_n_els(size-1);
    vector<int> mu_displ(size-1);
    for (int i = 0; i < size-1; i++){
        mu_n_els[i] = floor(mu/(size-1));
        if (i < mu % (size-1)){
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
    
    // Random number generators
    // To avoid communicating initial random points across ranks,
    // they are all initialized with the same seed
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

    // Covariance adaptation parameters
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
    mat arz_arx_arf;
    mat arz;
    mat arx;
    mat arz_rel(d, mu);
    mat arx_rel;

    if (rank == 0){
        arz_arx_arf = mat::Zero(d, 3*lambda);
        arz = mat::Zero(d, lambda);
        arx = mat::Zero(d, lambda);
        arx_rel = mat::Zero(d, mu);
    } else {
        arz_arx_arf = mat::Zero(d, 3*my_lambda);
    }

    // Random gaussian and input means
    vec zmean(d);
    vec xmean(d);

    generate(xmean.begin(), xmean.end(), unif_gen);

    // Covariance matrix and decomposition matrices
    mat B(d, d);
    mat my_B(my_d, d);
    mat D(d, d);
    mat BD(d, d);
    mat Container(d, d+3);
    mat my_BD(my_d, d);
    mat C(d, d);
    mat C_adj(d, d);

    B.setIdentity();
    D.setIdentity();
    BD.setIdentity();
    C.setIdentity();

    // Evaluation storage and counters
    double counteval = 0.;
    double eigeneval = 0.;
    vec arfitness;
    if (rank == 0){
        arfitness = vec::Zero(lambda);
    }
    
    // Path variables
    vec pc;
    if (rank == 0){
        pc = vec::Zero(d);
    }
    vec ps = vec::Zero(d);
    vec my_ps = vec::Zero(my_d);
    vec my_pc = vec::Zero(my_d);
    double hsig = 0.;

    // Covariance update matrices
    mat pc_pc(d, d);
    mat bdz_w_bdz(d, d);
    
    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos(d);
    vec gbest_pos_eig(d);
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;
    int iter = 0;
    int reached = 0;

    // Time measurements
    double gen_time(0);
    double gen_start;
    double gen_end;
    double upd_time(0);
    double upd_start;
    double upd_end;
    double eig_time(0);
    double eig_start;
    double eig_end;
    double mean_compute_time(0);
    double mean_compute_start;
    double mean_compute_end;

    double init_time = MPI_Wtime() - start_time;

    /************************************************************************************************************************
     * 4. INPUT SAMPLING AND FUNCTION EVALUATION
     ************************************************************************************************************************/
    while (iter == 0 || (iter > 0 && !stop.should_stop(iter, f.error(gbest_pos)))){
         /************************************************************************************************************************
         * DIAGNOSTICS
         ***********************************************************************************************************************/
        //  if (iter < 10 && rank == 1){
        //     cout << "--------------------------------- ITER " << iter << "---------------------------------------------------------------------------" << endl;
        //     cout << "xmean is: " << endl;
        //     for (int i = 0; i < d; i++){
        //         cout << xmean(i) << endl;
        //     }
        //     cout << "D is: " << endl;
        //     for (int i = 0; i < d; i++){
        //         cout << D(i, i) << endl;
        //     }
        //     cout << "B is: " << endl;
        //     for (int i = 0; i < d; i++){
        //         for (int j = 0; j < d; j++){
        //             cout << B(i, j) << " ";
        //         }
        //         cout << endl;
        //     }
        //     cout << "sigma is: " << sigma << endl;
        // }
        
        

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Updating B*D (it gets used multiple times in the next loop)
        gen_start = MPI_Wtime();
        
        // Sampling input points
        for (int k = 0; k < my_lambda; k++){
            generate(arz_arx_arf.col(k).begin(), arz_arx_arf.col(k).end(), norm_gen);
        }

        arz_arx_arf(Eigen::all, Eigen::seqN(my_lambda, my_lambda)) = sigma * BD * arz_arx_arf(Eigen::all, Eigen::seqN(0, my_lambda));
        arz_arx_arf(Eigen::all, Eigen::seqN(my_lambda, my_lambda)).colwise() += xmean;

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Input evaluation
        for (int j = my_lambda; j < 2 * my_lambda; j++){
            for (int i = 0; i < d; i++){
                tmpvec[i] = arz_arx_arf(i, j);
            }

            arz_arx_arf(0, my_lambda + j) = f.value(tmpvec);
        } 
        
        // Counting evaluations
        counteval += lambda; 

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Aggregating results
        if (rank == 0){
            MPI_Gatherv(MPI_IN_PLACE, d*3*my_lambda, MPI_DOUBLE, arz_arx_arf.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            MPI_Gatherv(arz_arx_arf.data(), d*3*my_lambda, MPI_DOUBLE, arz_arx_arf.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;


        if (rank == 0){
            // Assigning vector portions to correct vectors (attention to the move semantics)
            for (int i = 0; i < size; i++){
                arz(Eigen::all, Eigen::seqN(lambda_displ[i], lambda_n_els[i])) = move(arz_arx_arf(Eigen::all, Eigen::seqN(3*lambda_displ[i], lambda_n_els[i])));

                arx(Eigen::all, Eigen::seqN(lambda_displ[i], lambda_n_els[i])) = move(arz_arx_arf(Eigen::all, Eigen::seqN(3*lambda_displ[i] + lambda_n_els[i], lambda_n_els[i])));

                arfitness(Eigen::seqN(lambda_displ[i], lambda_n_els[i])) = move(arz_arx_arf(0, Eigen::seqN(3*lambda_displ[i] + 2 * lambda_n_els[i], lambda_n_els[i])));
            }

            gen_end = MPI_Wtime();
            gen_time += gen_end - gen_start;

            // Sorting by fitness
            mean_compute_start = MPI_Wtime();

            sort_according_to_vec(arz, arfitness);
            sort_according_to_vec(arx, arfitness);

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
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

            // Saving diagnostics
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, 0);
            }

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;

            history.emplace_back(f.error(tmpvec));
            if (gbest_val < best_possible || f.value(tmpvec) < gbest_val){
                gbest_pos = tmpvec;
                gbest_val = f.value(tmpvec);
            }

        /************************************************************************************************************************
        * 5. UPDATING MEANS, COVARIANCE AND STEP SIZE
        ************************************************************************************************************************/
            // Computing weighted means
            arz_rel = arz(Eigen::all, Eigen::seqN(0, mu));
            arx_rel = arx(Eigen::all, Eigen::seqN(0, mu));
        
            zmean = arz_rel * weights;
            xmean = arx_rel * weights;
            
            
            // if (iter % 100 == 0){
            //     cout << "Rank " << rank << " value of arx at " << iter << endl;
            //     for (int i = 0; i < mu; i++){
            //         for (int j = 0; j < d; j++){
            //             //cout << arx_rel(j, i) << " ";
            //         }

            //         //cout << endl;
            //     }
            // }
        }

        MPI_Bcast(arz_rel.data(), d * mu, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        mean_compute_end = MPI_Wtime();
        mean_compute_time += mean_compute_end - mean_compute_start;

        if (rank == 0){
            // Updating paths with newfound data
            upd_start = MPI_Wtime();

            // TODO MPI: merge communication
            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;
            bdz_w_bdz = mat::Zero(d, d);
            ps = (1 - cs) * ps + sqrt(cs * (2 - cs) * mueff) * B * zmean;
            hsig  = ps.norm()/(sqrt(1 - pow((1 - cs), 2. * counteval / lambda)) * chiN) < 1.4 + 2/(d+1);
            pc = (1 - cc) * pc + hsig * (sqrt(cc * (2 - cc) * mueff)) * BD * zmean;
            pc_pc = pc * pc.transpose();


        } else {
            // Preparing low-rank matrices for update of C
            mat my_arz_rel = arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank-1], mu_n_els[rank-1]));
            arz_rel = mat::Zero(d, mu);
            arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank-1], mu_n_els[rank-1])) = my_arz_rel;

            bdz_w_bdz = BD * arz_rel * weights.asDiagonal() * arz_rel.transpose() * BD.transpose();
        }

        //Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        // reached += 1;
        if (rank == 0){
            MPI_Reduce(MPI_IN_PLACE, bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        } else {
            MPI_Reduce(bdz_w_bdz.data(), bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        }

        if (rank == 0){
            // Updating covariance matrix C
            C = (1.+ c1 *(1.-hsig) * cc * (2.-cc)-c1-cmu) * C  +c1 *(pc_pc) + cmu * bdz_w_bdz;
        
            // Updating step-size sigma
            sigma = sigma * exp((cs/damps) * (ps.norm()/chiN - 1));
            /*
            sort(arfitness.begin(), arfitness.end());

            if (gbest_val == arfitness.coeffRef(ceil(0.7 * lambda))){
                sigma = sigma * exp(0.2 + cs/damps);
                // cout << "Warning: flat fitness, consider reformulating the objective" << endl;
            }
            */

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;

            upd_end = MPI_Wtime();
            upd_time += upd_end - upd_start;

            // Update of B and D 
            if (counteval - eigeneval > lambda / ((c1 + cmu) * 10 * d)){
                eigeneval = counteval;

                // Enforcing symmetry for stability
                C_adj = C.selfadjointView<Eigen::Upper>();

                eig_start = MPI_Wtime();

                // Eigendecomposition of C (using self-adjoint view)
                compute_eigenpairs_lapack(d, C_adj, D, B);
                eig_end = MPI_Wtime();
                eig_time += eig_end - eig_start;

                // Communication of results
                BD = B*D;
                Container(Eigen::all, Eigen::seqN(0, d)) = BD;
                Container(Eigen::all, d) = xmean;
                for (int i = 0; i < d; i++){
                    Container(i, d+1) = gbest_pos[i];
                }
                Container(0, d+2) = sigma;

            }
        }

        MPI_Bcast(Container.data(), d*(d+3), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        BD = Container(Eigen::all, Eigen::seqN(0, d));
        xmean = Container(Eigen::all, d);
        gbest_pos = vector<double>(Container(Eigen::all, d+1).data(), Container(Eigen::all, d+1).data() + Container(Eigen::all, d+1).size());
        sigma = Container(0, d+2);
        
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
        "cmaes_mpi_1",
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
        cout << "Initialization: " << init_time/elapsed << endl;
        cout << "Generation: " << gen_time/elapsed  << endl;
        cout << "Mean computation: " << mean_compute_time/elapsed << endl;
        cout << "Matrix update: " << upd_time/elapsed << endl;
        cout << "Eigendecomposition: " << eig_time/elapsed << endl;
        cout << "Total of these sections: " << (gen_time + eig_time + upd_time + init_time + mean_compute_time)/elapsed << endl;
    }


    return out;

}

OutputObject cmaes_mpi_2(const TestFunction& f, int d, const StopCriterion& stop, int n_points) {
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
    
    // Tracking total time
    double start_time = MPI_Wtime();

    // MPI setup
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // OpenBlas setup
    openblas_set_num_threads(size);

    // Number of dimensions considered per rank
    int my_d = floor(d/size);
    if (rank < d % size){
        my_d += 1;
    }

    // Assigned coordinates per rank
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

    // Number of points drawn per sampling round:
    // They can be automatically or manually chosen (taken from user)
    //int lambda = 4 + floor(3*log(d));
    int lambda = n_points;

    int my_lambda = floor(lambda/size);
    if (rank < lambda % size){
        my_lambda += 1;
    }

    // Assigned points per rank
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

    // Assigned point coordinates per rank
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

    // Number of points actually considered per sampling round
    int mu = floor(lambda/2);

    // Number of actually considered points per rank
    int my_mu = floor(mu/size);
    if (rank < mu % size){
        my_mu += 1;
    }

    // Assigned consdiered points per rank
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
    
    // Random number generators
    // To avoid communicating initial random points across ranks,
    // they are all initialized with the same seed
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

    // Covariance adaptation parameters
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

    generate(xmean.begin(), xmean.end(), unif_gen);

    // Covariance matrix and decomposition matrices
    mat B(d, d);
    mat my_B(my_d, d);
    mat D(d, d);
    mat BD(d, d);
    mat my_BD(my_d, d);
    mat C(d, d);
    mat C_adj(d, d);

    B.setIdentity();
    D.setIdentity();
    BD.setIdentity();
    C.setIdentity();

    // Evaluation storage and counters
    double counteval = 0.;
    double eigeneval = 0.;
    vec arfitness;
    if (rank == 0){
        arfitness = vec::Zero(lambda);
    } else {
        arfitness = vec::Zero(my_lambda);
    }
    
    // Path variables
    vec pc;
    if (rank == 0){
        pc = vec::Zero(d);
    }
    vec ps = vec::Zero(d);
    vec my_ps = vec::Zero(my_d);
    vec my_pc = vec::Zero(my_d);
    double hsig = 0.;

    // Covariance update matrices
    mat pc_pc(d, d);
    mat bdz_w_bdz(d, d);
    
    // Diagnostics
    vector<double> history;
    vector<double> gbest_pos(d);
    double best_possible = f.value(f.get_true_solution());
    double gbest_val = best_possible - 1;
    int iter = 0;
    int reached = 0;

    // Time measurements
    double gen_time(0);
    double gen_start;
    double gen_end;
    double upd_time(0);
    double upd_start;
    double upd_end;
    double eig_time(0);
    double eig_start;
    double eig_end;
    double mean_compute_time(0);
    double mean_compute_start;
    double mean_compute_end;

    double init_time = MPI_Wtime() - start_time;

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
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Updating B*D (it gets used multiple times in the next loop)
        BD = B * D;   

        gen_start = MPI_Wtime();
        
        // Sampling input points
        for (int k = 0; k < my_lambda; k++){
            generate(arz.col(k).begin(), arz.col(k).end(), norm_gen);
        }

        arx = sigma * BD * arz;
        arx.colwise() += xmean;

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Input evaluation
        for (int i = 0; i < my_lambda; i++){
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, i);
            }

            arfitness(i) = f.value(tmpvec);
        } 
        
        // Counting evaluations
        counteval += lambda; 

        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Aggregating results
        if (rank == 0){
            MPI_Gatherv(MPI_IN_PLACE, d*my_lambda, MPI_DOUBLE, arz.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(MPI_IN_PLACE, d*my_lambda, MPI_DOUBLE, arx.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(MPI_IN_PLACE, my_lambda, MPI_DOUBLE, arfitness.data(), lambda_n_els.data(), lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        } else {
            MPI_Gatherv(arz.data(), d*my_lambda, MPI_DOUBLE, arz.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(arx.data(), d*my_lambda, MPI_DOUBLE, arx.data(), d_lambda_n_els.data(), d_lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Gatherv(arfitness.data(), my_lambda, MPI_DOUBLE, arfitness.data(), lambda_n_els.data(), lambda_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
        gen_end = MPI_Wtime();
        gen_time += gen_end - gen_start;

        if (rank == 0){
            // Sorting by fitness
            mean_compute_start = MPI_Wtime();

            sort_according_to_vec(arz, arfitness);
            sort_according_to_vec(arx, arfitness);

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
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

            // Saving diagnostics
            for (int j = 0; j < d; j++){
                tmpvec[j] = arx(j, 0);
            }

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;

            history.emplace_back(f.error(tmpvec));
            if (gbest_val < best_possible || f.value(tmpvec) < gbest_val){
                gbest_pos = tmpvec;
                gbest_val = f.value(tmpvec);
            }

        /************************************************************************************************************************
        * 5. UPDATING MEANS, COVARIANCE AND STEP SIZE
        ************************************************************************************************************************/
            // Computing weighted means
            arz_rel = arz(Eigen::all, Eigen::seqN(0, mu));
            arx_rel = arx(Eigen::all, Eigen::seqN(0, mu));
        
            zmean = arz_rel * weights;
            xmean = arx_rel * weights;
            
            
            // if (iter % 100 == 0){
            //     cout << "Rank " << rank << " value of arx at " << iter << endl;
            //     for (int i = 0; i < mu; i++){
            //         for (int j = 0; j < d; j++){
            //             //cout << arx_rel(j, i) << " ";
            //         }

            //         //cout << endl;
            //     }
            // }
        }

        MPI_Bcast(gbest_pos.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(zmean.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(xmean.data(), d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(arz_rel.data(), d * mu, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        mean_compute_end = MPI_Wtime();
        mean_compute_time += mean_compute_end - mean_compute_start;
        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;
        
        // Updating paths with newfound data
        upd_start = MPI_Wtime();

        // TODO MPI: merge communication
        // Debugging
        // cout << "Rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        my_ps = ps(Eigen::seqN(d_displ[rank], d_n_els[rank]));
        my_B = B(Eigen::seqN(d_displ[rank], d_n_els[rank]), Eigen::all);
        my_ps = (1 - cs) * my_ps + sqrt(cs * (2 - cs) * mueff) * my_B * zmean;

        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " << 100 << endl;
        // reached += 1;

        // cout << "Rank " << rank << ": " << my_d << endl;
        // cout << "Rank " << rank << ": " << d_n_els[rank] << endl;
        // cout << "Rank " << rank << ": " << d_displ[rank] << endl;
        MPI_Allgatherv(my_ps.data(), my_d, MPI_DOUBLE, ps.data(), d_n_els.data(), d_displ.data(), MPI_DOUBLE, MPI_COMM_WORLD);
        hsig  = ps.norm()/(sqrt(1 - pow((1 - cs), 2. * counteval / lambda)) * chiN) < 1.4 + 2/(d+1);

        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " << "101" << endl;
        // reached += 1;

        my_BD = BD(Eigen::seqN(d_displ[rank], d_n_els[rank]), Eigen::all);
        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        // reached += 1;
        // cout << my_pc.rows() << endl;
        // cout << d_n_els[0] << endl;
        // cout << d_displ[0] << endl;
        // cout << my_BD.cols() << endl;
        // cout << zmean.rows() << endl;
        my_pc = (1 - cc) * my_pc + hsig * (sqrt(cc * (2 - cc) * mueff)) * my_BD * zmean;
        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        // reached += 1;
        MPI_Gatherv(my_pc.data(), my_d, MPI_DOUBLE, pc.data(), d_n_els.data(), d_displ.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        // Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        // reached += 1;

        // Preparing low-rank matrices for update of C
        mat my_arz_rel = arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank], mu_n_els[rank]));
        arz_rel = mat::Zero(d, mu);
        arz_rel(Eigen::all, Eigen::seqN(mu_displ[rank], mu_n_els[rank])) = my_arz_rel;

        bdz_w_bdz = BD * arz_rel * weights.asDiagonal() * arz_rel.transpose() * BD.transpose();

        //Debugging
        // cout << "iter " << iter  << " rank " << rank << " reached " <<  reached << endl;
        // reached += 1;
        if (rank == 0){
            MPI_Reduce(MPI_IN_PLACE, bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        } else {
            MPI_Reduce(bdz_w_bdz.data(), bdz_w_bdz.data(), d*d, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        }

        if (rank == 0){
            // Updating covariance matrix C
            pc_pc = pc * pc.transpose();
            C = (1.+ c1 *(1.-hsig) * cc * (2.-cc)-c1-cmu) * C  +c1 *(pc_pc) + cmu * bdz_w_bdz;
        
            // Updating step-size sigma
            sigma = sigma * exp((cs/damps) * (ps.norm()/chiN - 1));
            /*
            sort(arfitness.begin(), arfitness.end());

            if (gbest_val == arfitness.coeffRef(ceil(0.7 * lambda))){
                sigma = sigma * exp(0.2 + cs/damps);
                // cout << "Warning: flat fitness, consider reformulating the objective" << endl;
            }
            */

            // Debugging
            // cout << "Rank " << rank << " reached " <<  reached << endl;
            // reached += 1;

            upd_end = MPI_Wtime();
            upd_time += upd_end - upd_start;

            // Update of B and D 
            if (counteval - eigeneval > lambda / ((c1 + cmu) * 10 * d)){
                eigeneval = counteval;

                // Enforcing symmetry for stability
                C_adj = C.selfadjointView<Eigen::Upper>();

                eig_start = MPI_Wtime();

                // Eigendecomposition of C (using self-adjoint view)
                compute_eigenpairs_lapack(d, C_adj, D, B);

            }
        }
        MPI_Bcast(B.data(), d*d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(D.data(), d*d, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(&sigma, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        eig_end = MPI_Wtime();
        eig_time += eig_end - eig_start;
        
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
        "cmaes_mpi_2",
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
        cout << "Initialization: " << init_time/elapsed << endl;
        cout << "Generation: " << gen_time/elapsed  << endl;
        cout << "Mean computation: " << mean_compute_time/elapsed << endl;
        cout << "Matrix update: " << upd_time/elapsed << endl;
        cout << "Eigendecomposition: " << eig_time/elapsed << endl;
        cout << "Total of these sections: " << (gen_time + eig_time + upd_time + init_time + mean_compute_time)/elapsed << endl;
    }
    

    return out;
}

OutputObject cmaes_mpi(const TestFunction& f, int d, const StopCriterion& stop, int n_points, int cmaes_v){
    if (cmaes_v == 2){
        return cmaes_mpi_2(f, d, stop, n_points);
    }

    return cmaes_mpi_1(f, d, stop, n_points);
}