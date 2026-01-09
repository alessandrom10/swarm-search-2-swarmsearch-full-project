import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict

# -----------------------------------------------------------------------------
# Updated Columns and Directory Parameters
# -----------------------------------------------------------------------------

# File now includes the following columns:
#   ["max_iter", "tol", "it_n", "delta_x", "final_t"]
FILE_COLUMNS = ["max_iter", "tol", "it_n", "delta_x", "final_t"]

# Directory structure NO LONGER includes stop_idx
# It is now ONLY:
#   algo / test_f / dim / n_points / n_cores /
DIR_PARAMS = ["algo", "test_f", "dim", "n_points", "n_cores"]


# Algo directory names are too expressive, and they need to be remapped in order to be actually usable
algo_name = {"cmaes_mpi_1": "cmaes", "cmaes_mpi_2": "cmaes", "cmaes_serial": "cmaes", "pso_serial": "pso", "pso_mpi": "pso", "rcga_serial": "rcga", "rcga_mpi": "rcga", "de_serial": "de", "de_mpi": "de"}

def compare_name(key, value):
    if key == "algo":
        return algo_name[value]
    
    else: 
        return str(value)



def load_file_data(file_path):
    with open(file_path, "r") as f:
        header = f.readline().strip().split()
    data = np.loadtxt(file_path, skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return header, data


def extract_dir_params(path_parts):
    """Extract directory parameters from path parts."""
    return {
        "algo": path_parts[-5],
        "test_f": path_parts[-4],
        "dim": int(path_parts[-3]),
        "n_points": int(path_parts[-2]),
        "n_cores": int(path_parts[-1]),
    }


def satisfies_fixed_params(file_data, fixed_params, compare, compare_values):
    header, data = file_data

    for key, val in fixed_params.items():
        # -----------------------------
        # Parameters coming from file columns
        # -----------------------------
        if key in FILE_COLUMNS:
            idx = header.index(key)
            if not np.allclose(data[:, idx], val):
                return False
        elif key in DIR_PARAMS:
            continue
        else:
            raise ValueError(f"Unknown fixed parameter: {key}")
        
    if compare_values[0] == False and str(compare) in FILE_COLUMNS:
        idx = header.index(str(compare))
        flag = False
        for el in compare_values[1]:
            if np.allclose(data[:, idx], float(el)):
                flag = True
        
        return flag


    return True

def actually_finished(file_data):
    header, data = file_data

    converged = float(data[-1][1]) >= float(data[-1][3])

    return converged


def extract_data(dir_params, file_data, x, all):
    header, data = file_data

    if all:
        if x in DIR_PARAMS:
            return np.array([float(dir_params[x])] * len(data))

        if x in FILE_COLUMNS:
            return data[:, header.index(x)]
    else: 
        if x in DIR_PARAMS:
            return np.array([float(dir_params[x])])

        if x in FILE_COLUMNS:
            return np.array([data[-1, header.index(x)]])

    raise ValueError(f"Unknown parameter: {x}")


def stop_searching(fixed_params, key, dir, compare, compare_values):
    if not dir.is_dir():
        return True

    if key in fixed_params:
        if str(fixed_params[key]) != compare_name(key, dir.name):
            return True
        
    if compare_values[0] == False and str(compare) == key and compare_name(key, dir.name) not in compare_values[1]:
        return True
    
    return False

# -----------------------------------------------------------------------------
# Aggregated Plots
# -----------------------------------------------------------------------------

def plot_average_results(fixed_params, x, y, req_finished, compare, compare_values, save_path, scalex, scaley, plot_theor):
    tests_dir = Path("./tests")
    required_finish = bool(req_finished)
    curves = []

    # Tracking, if necessary, all the compare values that will be compared upon
    if compare is None or compare_values is None:
        compare_values_info = [True, compare is not None]
        if compare is not None:
            curves = defaultdict()
    else:
        compare_values_info = [False, compare_values]
        curves = {str(el): [] for el in compare_values}

    potential = 0
    discarded = 0

    for algo_dir in tests_dir.iterdir():          
        if stop_searching(fixed_params, "algo", algo_dir, compare, compare_values_info):
            continue

        for test_f_dir in algo_dir.iterdir():
            if stop_searching(fixed_params, "test_f", test_f_dir, compare, compare_values_info):
                continue

            for dim_dir in test_f_dir.iterdir():
                if stop_searching(fixed_params, "dim", dim_dir, compare, compare_values_info):
                    continue

                for np_dir in dim_dir.iterdir():
                    if stop_searching(fixed_params, "n_points", np_dir, compare, compare_values_info):
                        continue
                
                    for nc_dir in np_dir.iterdir():
                        if stop_searching(fixed_params, "n_cores", nc_dir, compare, compare_values_info):
                            continue
                        
                        dir_params = extract_dir_params(nc_dir.parts)

                        for file in nc_dir.glob("*.txt"):
                            header, data = load_file_data(file)
                            file_data = (header, data)

                            if not satisfies_fixed_params(file_data, fixed_params, compare, compare_values_info):
                                continue
                            
                            # At this point, only if the test did not converge the
                            # run is discarded
                            potential += 1

                            if required_finish and not actually_finished(file_data):
                                discarded += 1
                                continue

                            # If not present, we need to update the list of possible values for the comparison
                            if compare_values_info[0] and compare_values_info[1]:
                                if compare_name(compare, dir_params[compare]) not in curves.keys():
                                    curves[compare_name(compare, dir_params[compare])] = []
                            
                            # Only if the number of iterations is considered on the x axis
                            # it makes sense to take all points. Otherwise, only the last needs to be considered.
                            if x == "it_n":
                                x_arr = extract_data(dir_params, file_data, x, True)
                                y_arr = extract_data(dir_params, file_data, y, True)
                            else:
                                x_arr = extract_data(dir_params, file_data, x, False)
                                y_arr = extract_data(dir_params, file_data, y, False)
                            
                            if compare is not None:
                                curves[compare_name(compare, dir_params[compare])].append((x_arr, y_arr))
                            else: 
                                curves.append((x_arr, y_arr))

    frac_discarded = 0

    # If nothing matched, avoid empty plot
    if not curves:
        print(f"[WARNING] No matching runs found for {fixed_params}. Empty plot skipped.")
        return 1
    
    # Utility variables for theoretical scaling lines
    p = []
    serial_time = {}
    
    plt.figure(figsize=(10, 6))

    if compare is not None:
        for compare_value, value_list in curves.items():
            bucket = defaultdict(list)
            for x_arr, y_arr in value_list:
                for xi, yi in zip(x_arr, y_arr):
                    bucket[xi].append(yi)

            xs = np.array(sorted(bucket.keys()))

            means = np.array([np.mean(bucket[xv]) for xv in xs])
            serial_time[compare_value] = means[0]
            stds  = np.array([np.std(bucket[xv]) for xv in xs])

            upper = means + 2 * stds
            lower = means - 2 * stds
            
            p.append(plt.plot(xs, means, label=compare + " = " + compare_value))
            plt.fill_between(xs, lower, upper, alpha=0.3)

        plt.legend()
    else: 
        bucket = defaultdict(list)
        
        for x_arr, y_arr in curves:
            for xi, yi in zip(x_arr, y_arr):
                bucket[xi].append(yi)

        xs = np.array(sorted(bucket.keys()))

        means = np.array([np.mean(bucket[xv]) for xv in xs])
        serial_time = means[0]
        stds  = np.array([np.std(bucket[xv]) for xv in xs])

        upper = means + 2 * stds
        lower = means - 2 * stds
        

        p = plt.plot(xs, means)
        plt.fill_between(xs, lower, upper, alpha=0.3)

    
    # Inserting optimal scaling line, if necessary
    if plot_theor:
        if compare is not None:
            i = 0
            for compare_value, value_list in curves.items():
                bucket_theoretical = defaultdict(list)

                for x_arr, y_arr in value_list:
                    for xi, yi in zip(x_arr, y_arr):
                        bucket_theoretical[xi].append(serial_time[compare_value]/xi)

                xs = np.array(sorted(bucket_theoretical.keys()))
                means = np.array([np.mean(bucket_theoretical[xv]) for xv in xs])

                plt.plot(xs, means, "--", color = p[i][0].get_color())
                i+=1

        else: 
            bucket_theoretical = defaultdict(list)

            for x_arr, y_arr in curves:
                for xi, yi in zip(x_arr, y_arr):
                    bucket_theoretical[xi].append(serial_time/xi)

            xs = np.array(sorted(bucket_theoretical.keys()))
            means = np.array([np.mean(bucket_theoretical[xv]) for xv in xs])

            plt.plot(xs, means, "--", color = p[0].get_color())



    xlegend = int(logxscale) * " (log scale)"
    ylegend = int(logyscale) * " (log scale)"
    plt.xlabel(x + xlegend)
    plt.ylabel(y + ylegend)

    title = "Plotting " + y + " vs " + x + " (mean ± 2σ) with settings:\n\n" 
    for key, value in fixed_params.items():
        title += key + ": " + str(value) + "    "
    plt.title(title)
    plt.grid(True)
    if scalex:
        plt.xscale("log")
    if scaley:
        plt.yscale("log")

    plt.savefig("plots/" + save_path + ".png", dpi=300, bbox_inches="tight")
    plt.close()

    if (potential > 0):
        frac_discarded = discarded / potential
    return frac_discarded

'''
def plot_median_results(fun_name, fixed_params, x, y, save_path):
    tests_dir = Path("./tests")
    curves = []

    test_f_dir = tests_dir / Path(fun_name)

    for test_f_dir in tests_dir.iterdir():
        if not test_f_dir.is_dir(): continue

        for dim_dir in test_f_dir.iterdir():
            if not dim_dir.is_dir(): continue

            for np_dir in dim_dir.iterdir():
                if not np_dir.is_dir(): continue

                for nc_dir in np_dir.iterdir():
                    if not nc_dir.is_dir(): continue

                    dir_params = extract_dir_params(nc_dir.parts)

                    for file in nc_dir.glob("*.txt"):
                        header, data = load_file_data(file)
                        file_data = (header, data)

                        if not satisfies_fixed_params(dir_params, file_data, fixed_params):
                            continue

                        x_arr = extract_x(dir_params, file_data, x)
                        y_arr = extract_y(dir_params, file_data, y)

                        curves.append((x_arr, y_arr))

    if not curves:
        print(f"[WARNING] No matching runs found for {fixed_params}. Empty plot skipped.")
        return

    bucket = defaultdict(list)
    for x_arr, y_arr in curves:
        for xi, yi in zip(x_arr, y_arr):
            bucket[xi].append(yi)

    xs = np.array(sorted(bucket.keys()))
    medians = np.array([np.median(bucket[xv]) for xv in xs])

    plt.figure(figsize=(10, 6))
    plt.plot(xs, medians, label="median y(x)")

    plt.xlabel(x)
    plt.ylabel(y)
    plt.title(f"{y} vs {x} (median)")
    plt.grid(True)
    plt.legend()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
'''

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate plots from experiment outputs.\n All the non-fixed parameter will be averaged upon."
    )

    # -------------------------------------------------------------------------
    # Choice of plot type
    # -------------------------------------------------------------------------
    '''
    parser.add_argument(
        "--mode",
        type=str,
        default="average",
        choices=["average", "median"],
        help="Type of aggregate plot to generate.",
    )
    '''

    # -------------------------------------------------------------------------
    # x and y axis
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--x",
        type=str,
        required=True,
        help=f"x-axis parameter (one of {DIR_PARAMS + FILE_COLUMNS})",
    )

    parser.add_argument(
        "--y",
        type=str,
        required=True,
        help=f"y-axis parameter (one of {DIR_PARAMS + FILE_COLUMNS})",
    )

    # -------------------------------------------------------------------------
    # Fixed parameters
    # Allowed: algo, test_f, dim, n_points, n_cores, max_iter, tol
    # -------------------------------------------------------------------------
    for p in DIR_PARAMS + FILE_COLUMNS:
        if p in ["it_n", "delta_x", "final_t"]:
            continue

        parser.add_argument(
            f"--{p}",
            type=str,
            help=f"Fix the parameter '{p}' to a specific value.",
        )

    # -------------------------------------------------------------------------
    # Actually finished
    # Allowed: 0, 1
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--finished",
        type=int,
        help="1: only runs that converged will be considered. 0: all of them",
    )

    # -------------------------------------------------------------------------
    # Use log scale on x axis
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--logxscale",
        type=int,
        help="1: Use log scale on x axis. 0: use linear scale",
    )

     # -------------------------------------------------------------------------
    # Use log scale on y axis
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--logyscale",
        type=int,
        help="1: Use log scale on y axis. 0: use linear scale",
    )

    # -------------------------------------------------------------------------
    # Comparison parameter
    # Allowed: algo, f, dim, n_points, n_cores, max_iter, tol
    # Not allowed: x, y or anything fixed
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--compare",
        type=str,
        help=f"Insert the parameter you want to compare across. All plots will be on the same graph.\nDo not insert the same value of x, y or any fixed parameter. Possible values: {DIR_PARAMS}",
    )

    # -------------------------------------------------------------------------
    # Comparison parameter values
    # Allowed: value related to the compare parameter
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--compare_only",
        type=str,
        help="Insert the values of the compare parameters you want to consider.\nIf absent, all possible values will be taken in consideration.",
    )

    # -------------------------------------------------------------------------
    # Comparison parameter values
    # Allowed: 1 for true, 0 for false
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--scale_line",
        type=int,
        help="With 1, it shows what the line showing what strong scaling should look like"
    )

    # -------------------------------------------------------------------------
    # Output file
    # -------------------------------------------------------------------------
    '''
    parser.add_argument(
        "--out",
        type=str,
        required=True,
        help="Output file path for the generated plot (.png recommended).",
    )
    '''
    args = parser.parse_args()
    no_error = True

    # -------------------------------------------------------------------------
    # Build fixed_params dictionary
    # Only include parameters the user actually provided
    # -------------------------------------------------------------------------
    fixed_params = {}
    output_name = ""
    for p in DIR_PARAMS + FILE_COLUMNS:
        if p in ["it_n", "delta_x", "final_t"]:
            continue

        val = getattr(args, p)
        if val is not None:
            # Update output name
            output_name += p + "-" + val + "---" 

            # Convert integer-valued directory params properly
            if p in ["dim", "n_points", "n_cores", "max_iter"]:
                val = int(val)
            elif p in ["tol"]:
                val = float(val)
            fixed_params[p] = val

    # Correctness checking for compare variable
    if getattr(args, "compare") is not None:
        if args.compare == args.x or args.compare == args.y:
            print("Error, you cannot compare the variables you are plotting x or y on")
            no_error = False

        if args.compare in fixed_params.keys():
            print("Error, you cannot compare the variables you fixed")
            no_error = False

        
        if args.compare not in DIR_PARAMS:
            print("Error, you cannot compare on this variable")
            no_error = False

        if getattr(args, "compare_only") is not None:
            args.compare_only = args.compare_only.split()

        output_name += "comp_" + args.compare + "---"

    if getattr(args, "finished") is not None and args.finished == 1:
        output_name += "finished---"

    output_name = output_name[:-3]

    # Correct axis scale
    logxscale = False
    logyscale = False

    if getattr(args, "logxscale") is not None and args.logxscale == 1:
        logxscale = True

    if getattr(args, "logyscale") is not None and args.logyscale == 1:
        logyscale = True
    # -------------------------------------------------------------------------
    # Dispatch plot type
    # -------------------------------------------------------------------------
    #if args.mode == "average":
    if no_error:
        discarded = plot_average_results(fixed_params, args.x, args.y, args.finished, args.compare, args.compare_only, output_name, logxscale, logyscale, args.scale_line)
    #else:
    #    plot_median_results(fixed_params, args.x, args.y, args.out)
        print(f"A fraction of {discarded} tests did not actually converge and were not plotted")