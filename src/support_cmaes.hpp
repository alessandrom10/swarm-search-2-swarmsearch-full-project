#ifndef SUPPORT_CMAES_HPP
#define SUPPORT_CMAES_HPP

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <bits/stdc++.h>

using mat = Eigen::MatrixXd;
using vec = Eigen::VectorXd;
using namespace std;

extern "C" int openblas_get_num_threads();
extern "C" {
  #include <lapacke.h>
};

void compute_eigenpairs_lapack(const int n, mat &C, mat &D, mat &B){
    vec evals(n);

    B = C;

    // Column-major LAPACK call 
    LAPACKE_dsyevd(
        LAPACK_COL_MAJOR,
        'V',     // compute eigenvalues + eigenvectors
        'U',     // use upper triangle
        (lapack_int)n,
        B.data(),
        (lapack_int)n,
        evals.data()
    );
    
    // cout << "OpenBLAS threads = " << openblas_get_num_threads() << endl;
    
    // Clamp eigenvalues to avoid sqrt of tiny negative values
    const double eps = 1e-20;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(evals[i]) || evals[i] < eps) evals[i] = eps;
    } 
    D.diagonal() = evals;
    D = D.cwiseSqrt();

    return;
}

void compute_eigenpairs_eigen(const int n, const mat &C, mat &D, mat &B){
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

#endif