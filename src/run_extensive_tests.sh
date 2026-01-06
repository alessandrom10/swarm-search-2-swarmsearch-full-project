#!/bin/bash

# -----------------------------------------------------------------------------
# run_extensive_tests.sh
# -----------------------------------------------------------------------------
#
# This script performs extensive testing over multiple optimization algorithms
# (PSO, RCGA, CMA-ES) and generates comparison plots.
#
# Usage:
#   ./run_extensive_tests.sh [options]
#
# Options:
#   --algorithms <list>   List of algorithms to test (pso, rcga, cmaes, all).
#                         Default: "all"
#   --n_tests <int>       Number of runs for each parameter combination.
#                         Default: 5
#   --dims <list>         List of problem dimensions.
#                         Default: "3 4"
#   --n_points <list>     List of swarm sizes.
#                         Default: "50 100"
#   --max_iters <list>    List of maximum iterations.
#                         Default: "100"
#   --error_tols <list>   List of stopping tolerances.
#                         Default: "0.001"
#   --eta_c_values <list> List of eta_c values for RCGA.
#                         Default: "20.0"
#   --eta_m_values <list> List of eta_m values for RCGA.
#                         Default: "20.0"
#   --cmaes_v             Implementation used for the parallel version of CMAES.
#                         Default: "1"
#   --n_cores <list>      List of numbers of cores to use. '1' means serial.
#                         Default: "1 2 4"
#   --functions <list>    List of functions to test, space-separated or "all".
#                         Default: "all"
#   --help                Show this help message.
#
# -----------------------------------------------------------------------------

# Default Parameters
ALGORITHMS="all"
N_TESTS="5"
DIMS="50 200"
N_POINTS="100"
MAX_ITERS="1000000"
ERROR_TOLS="0.000001 0.0000000001"
ETA_C_VALUES="20.0"
ETA_M_VALUES="20.0"
CMAES_V="1 2"
N_CORES="1 2 4 8 16"
FUNCTIONS="Rosenbrock HappyCat"

# Function Definitions

show_help() {
    grep -E '^# ?' "$0" | cut -c3-
    exit 0
}

# Argument Parsing
while [[ $# -gt 0 ]]; do
    case "$1" in
        --algorithms) shift; ALGORITHMS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do ALGORITHMS+="$1 "; shift; done;;
        --n_tests) N_TESTS="$2"; shift 2;; 
        --dims) shift; DIMS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do DIMS+="$1 "; shift; done;; 
        --n_points) shift; N_POINTS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do N_POINTS+="$1 "; shift; done;; 
        --max_iters) shift; MAX_ITERS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do MAX_ITERS+="$1 "; shift; done;; 
        --error_tols) shift; ERROR_TOLS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do ERROR_TOLS+="$1 "; shift; done;; 
        --eta_c_values) shift; ETA_C_VALUES=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do ETA_C_VALUES+="$1 "; shift; done;; 
        --eta_m_values) shift; ETA_M_VALUES=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do ETA_M_VALUES+="$1 "; shift; done;; 
        --cmaes_v) shift; CMAES_V=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do CMAES_V+="$1 "; shift; done;; 
        --n_cores) shift; N_CORES=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do N_CORES+="$1 "; shift; done;; 
        --functions) shift; FUNCTIONS=""; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do FUNCTIONS+="$1,"; shift; done; FUNCTIONS=${FUNCTIONS%,};; 
        --help) show_help;; 
        *) 
            echo "Unknown parameter: $1"
            show_help;; 
    esac
done

if [ -z "$FUNCTIONS" ]; then
    FUNCTIONS="all"
fi

if [ -z "$ALGORITHMS" ]; then
    ALGORITHMS="all"
fi

# Resolve algorithms
if [[ "$ALGORITHMS" == "all" ]]; then
    algos_to_run="pso rcga cmaes"
else
    algos_to_run=$ALGORITHMS
fi

# Main Execution

# 1. Clean up previous runs and build executables
echo "=== Building executables ==="
if [ -f "Makefile" ]; then
    make distclean
    make all
else
    echo "Makefile not found. Skipping build."
    exit 1
fi
echo ""

# 2. Run tests
echo "=== Running tests ==="
param_file="./run_parameters.json"

# Save parameter combinations in JSON for the plotting script
echo "[" > "$param_file"
first_entry=true
for dim_val in $DIMS; do
    for npts in $N_POINTS; do
        for maxit in $MAX_ITERS; do
            for etol in $ERROR_TOLS; do
                for etac in $ETA_C_VALUES; do
                    for etam in $ETA_M_VALUES; do
                        for cmaes_v in $CMAES_V; do
                            for ncore in $N_CORES; do
                                if ! $first_entry; then
                                    echo "," >> "$param_file"
                                fi
                                first_entry=false
                                echo "  {\"dim\": $dim_val, \"n_points\": $npts, \"max_iter\": $maxit, \"error_tol\": $etol, \"eta_c\": $etac, \"eta_m\": $etam, \"cmaes_v\": $cmaes_v \"n_cores\": $ncore}" >> "$param_file"
                            done
                        done
                    done
                done
            done
        done
    done
done
echo "]" >> "$param_file"


for algo in $algos_to_run; do
    echo "--- Algorithm: $algo ---"
    
    for dim_val in $DIMS; do
        for npts in $N_POINTS; do
            for maxit in $MAX_ITERS; do
                for etol in $ERROR_TOLS; do
                    for etac in $ETA_C_VALUES; do
                        for etam in $ETA_M_VALUES; do
                            for cmaes_v in $CMAES_V; do
                                for ncore in $N_CORES; do
                                    for function in $FUNCTIONS; do
                                        for ((i=0; i<N_TESTS; i++)); do
                                            echo "RUN $i: algo=$algo dim=$dim_val n_points=$npts max_iter=$maxit tol=$etol eta_c=$etac eta_m=$etam cmaes_v=$cmaes_v n_cores=$ncore function=$function"

                                            if [[ "$ncore" -eq 1 ]]; then
                                                # SERIAL
                                                case "$algo" in
                                                    pso) timeout 3m ./main_pso_serial.out "$dim_val" "$npts" "$maxit" "$etol" "$function"
                                                    ;; 
                                                    rcga) timeout 3m ./main_rcga_serial.out "$dim_val" "$npts" "$maxit" "$etol" "$etac" "$etam" "$function"
                                                    ;; 
                                                    cmaes) timeout 3m ./main_cmaes_serial.out "$dim_val" "$npts" "$maxit" "$etol" "$function"
                                                    ;;
                                                    *) echo "Unknown algorithm: $algo"
                                                    ;;
                                                esac
                                            else
                                                # PARALLEL
                                                case "$algo" in
                                                    pso) timeout 3m mpiexec -np "$ncore" ./main_pso_parallel.out "$dim_val" "$npts" "$maxit" "$etol" "$function"
                                                    ;; 
                                                    rcga) timeout 3m mpiexec -np "$ncore" ./main_rcga_parallel.out "$dim_val" "$npts" "$maxit" "$etol" "$etac" "$etam" "$function"
                                                    ;; 
                                                    cmaes) timeout 3m mpiexec -np "$ncore" ./main_cmaes_parallel.out "$dim_val" "$npts" "$maxit" "$etol" "$cmaes_v" "$function"
                                                    ;;
                                                    *) echo "Unknown algorithm: $algo"
                                                    ;;
                                                esac
                                            fi
                                        done
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
    echo ""
done

echo "All tests completed."
echo ""


# 3. Generate plots
#echo "=== Generating plots ==="
#make run_plots

echo "Script finished."