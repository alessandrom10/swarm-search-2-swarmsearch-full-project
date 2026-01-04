import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- Configuration ---
# These should match the settings in run_extensive_tests.sh
# and the output structure of the C++ programs.
BASE_DIR = 'tests'
PARAMS_FILE = 'run_parameters.json'
RUNS_PER_CASE = 5 # Should be same as --n_tests
ALGORITHMS = ['pso', 'rcga'] # 'cmaes' will be added later.
FUNCTIONS = ['Schwefel', 'Griewank'] # Add more if needed

# --- Data Loading ---

def load_data():
    """
    Loads all test results into a pandas DataFrame.
    Assumes a directory structure: <BASE_DIR>/<algo>/<func>/<dim>/<n_points>/<n_cores>/
    """
    all_results = []
    
    # Correctly locate the params file relative to the script's execution directory
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
    params_path = os.path.join(script_dir, PARAMS_FILE)

    try:
        with open(params_path, 'r') as f:
            params = json.load(f)
    except FileNotFoundError:
        print(f"Error: '{PARAMS_FILE}' not found in the execution directory.")
        return pd.DataFrame()


    unique_params = { (p['dim'], p['n_points']) for p in params }
    n_cores_options = sorted(list({p['n_cores'] for p in params}))
    
    # Correctly locate the base tests directory
    base_test_dir = os.path.join(script_dir, BASE_DIR)

    for algo in ALGORITHMS:
        for func in FUNCTIONS:
            for dim, n_points in unique_params:
                for n_cores in n_cores_options:
                    
                    data_path = os.path.join(base_test_dir, algo, func, str(dim), str(n_points), str(n_cores))
                    
                    if not os.path.isdir(data_path):
                        #print(f"Warning: Directory not found, skipping: {data_path}")
                        continue
                        
                    # Load timing data
                    timing_file = os.path.join(data_path, 'timing.csv')
                    try:
                        times = pd.read_csv(timing_file, header=None, names=['time']).time
                    except FileNotFoundError:
                        #print(f"Warning: timing.csv not found, skipping: {data_path}")
                        continue

                    # Load convergence data for each run
                    for i in range(RUNS_PER_CASE):
                        run_file = os.path.join(data_path, f'run_{i}.csv')
                        try:
                            run_data = pd.read_csv(run_file, header=None, names=['iteration', 'best_value'])
                            run_data['run'] = i
                            run_data['time'] = times.get(i, np.nan)
                            run_data['algo'] = algo
                            run_data['function'] = func
                            run_data['dim'] = dim
                            run_data['n_points'] = n_points
                            run_data['n_cores'] = n_cores
                            all_results.append(run_data)
                        except FileNotFoundError:
                            #print(f"Warning: {run_file} not found, skipping.")
                            continue

    if not all_results:
        print("Error: No result data found. Make sure the C++ executables produce output in the expected format and location.")
        return pd.DataFrame()

    return pd.concat(all_results, ignore_index=True)

# --- Plotting Functions ---

def plot_scalability(df):
    """Plots execution time vs. number of cores."""
    print("Generating scalability plots...")
    scalability_df = df.groupby(['algo', 'function', 'dim', 'n_points', 'n_cores']).time.mean().reset_index()
    
    for (func, dim, n_points), group in scalability_df.groupby(['function', 'dim', 'n_points']):
        plt.figure(figsize=(10, 6))
        
        serial_times = {}
        for algo in group.algo.unique():
             serial_time_df = group[(group.algo == algo) & (group.n_cores == 1)]
             if not serial_time_df.empty:
                serial_times[algo] = serial_time_df.time.iloc[0]

        for algo in group.algo.unique():
            algo_df = group[group.algo == algo]
            plt.plot(algo_df.n_cores, algo_df.time, marker='o', linestyle='-', label=f'{algo.upper()}')
        
        # Plot ideal speedup for reference
        for algo, serial_time in serial_times.items():
            cores = sorted(group.n_cores.unique())
            if not cores: continue
            ideal_speedup = [serial_time / c for c in cores]
            plt.plot(cores, ideal_speedup, linestyle='--', color='gray', label=f'Ideal Speedup ({algo.upper()})')

        plt.title(f'Scalability on {func} (dim={dim}, n_points={n_points})')
        plt.xlabel('Number of Cores')
        plt.ylabel('Average Execution Time (s)')
        plt.grid(True)
        plt.legend()
        plt.xticks(sorted(group.n_cores.unique()))
        plt.savefig(f'scalability_{func}_dim{dim}_npts{n_points}.png')
        plt.close()

def plot_convergence(df):
    """Plots best value vs. iteration."""
    print("Generating convergence plots...")
    
    for (func, dim, n_points), group in df.groupby(['function', 'dim', 'n_points']):
        plt.figure(figsize=(12, 7))
        
        # Compare algorithms for serial case
        serial_df = group[group.n_cores == 1]
        if not serial_df.empty:
            sns.lineplot(data=serial_df, x='iteration', y='best_value', hue='algo', errorbar='sd')
            plt.title(f'Convergence on {func} (Serial, dim={dim}, n_points={n_points})')
            plt.ylabel('Best Value')
            plt.xlabel('Iteration')
            plt.yscale('log')
            plt.grid(True)
            plt.legend(title='Algorithm')
            plt.savefig(f'convergence_serial_{func}_dim{dim}_npts{n_points}.png')
            plt.close()

        # Compare serial vs parallel for each algorithm
        for algo in ALGORITHMS:
            algo_df = group[group.algo == algo]
            if not algo_df.empty:
                plt.figure(figsize=(12, 7))
                sns.lineplot(data=algo_df, x='iteration', y='best_value', hue='n_cores', palette='viridis', errorbar='sd')
                plt.title(f'Convergence of {algo.upper()} on {func} (dim={dim}, n_points={n_points})')
                plt.ylabel('Best Value')
                plt.xlabel('Iteration')
                plt.yscale('log')
                plt.grid(True)
                plt.legend(title='Number of Cores')
                plt.savefig(f'convergence_{algo}_{func}_dim{dim}_npts{n_points}.png')
                plt.close()


def plot_performance_comparison(df):
    """Generates boxplots for final best value and time."""
    print("Generating performance comparison plots...")
    final_results = df.loc[df.groupby(['algo', 'function', 'dim', 'n_points', 'n_cores', 'run']).iteration.idxmax()]

    for (func, dim, n_points), group in final_results.groupby(['function', 'dim', 'n_points']):
        # Boxplot for final best value (log scale)
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=group, x='algo', y='best_value', hue='n_cores')
        plt.title(f'Final Best Value on {func} (dim={dim}, n_points={n_points})')
        plt.ylabel('Final Best Value (log scale)')
        plt.xlabel('Algorithm')
        plt.yscale('log')
        plt.grid(True, which="both", ls="--")
        plt.savefig(f'final_value_{func}_dim{dim}_npts{n_points}.png')
        plt.close()

        # Boxplot for execution time
        plt.figure(figsize=(10, 6))
        sns.boxplot(data=group, x='algo', y='time', hue='n_cores')
        plt.title(f'Execution Time on {func} (dim={dim}, n_points={n_points})')
        plt.ylabel('Execution Time (s)')
        plt.xlabel('Algorithm')
        plt.grid(True, axis='y')
        plt.savefig(f'exec_time_{func}_dim{dim}_npts{n_points}.png')
        plt.close()

# --- Main ---

def main():
    """Main function to load data and generate all plots."""
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '.'
    df = load_data()
    if df.empty:
        return

    # Create a directory for plots inside 'src'
    plots_dir = os.path.join(script_dir, 'plots')
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)
    os.chdir(plots_dir)
    
    # Generate plots
    plot_scalability(df)
    plot_convergence(df)
    plot_performance_comparison(df)
    
    print(f"\nPlots generated successfully in '{plots_dir}' directory.")
    print("Please check the warnings above if some data was not found.")
    print("\nAssumptions made:")
    print("1. Results are in 'src/tests/<algo>/<func>/<dim>/<n_points>/<n_cores>/'")
    print("2. Each run's convergence is in 'run_<i>.csv' (iteration,best_value)")
    print("3. Execution times are in 'timing.csv' in the same directory, one time per run.")

if __name__ == "__main__":
    main()
