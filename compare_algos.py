import time
import os
import json
import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
from colorama import Fore, Style, init

init(autoreset=True)

try:
    from ttp_instance import TTPInstance
    from ttp_generator import TTPGenerator
    import ttp_algorithms
except ImportError:
    print(f"{Fore.RED}Error: Required files (ttp_instance.py, ttp_generator.py, solve.py) not found.{Style.RESET_ALL}")
    exit(1)

# --- CONFIGURATION ---
ITERATIONS_PER_CONFIG = 5
KW_KCTSP = 0.0001
TIME_CUTOFF = 1.0 # seconds (TODO: maybe don't limit algorithms to TIME_CUTOFF exactly so they get disqualified immediately if they exceed this?)
FIXED_COUNT = 10 # Fixed dimension when varying the other

# Logarithmic sampling
SIZES = np.unique(np.logspace(np.log10(50), np.log10(100), num=3).astype(int))

DIRS = {
    "instances": "benchmark/instances",
    "results": "benchmark/results",
    "plots": "benchmark/plots"
}


def ensure_directories():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


def get_algorithm_color_map():
    return {
        'Random': '#1f77b4',
        'NN': '#ff7f0e',
        'NN+2-Opt': '#98df8a',
        'NN+2-Opt+BitFlip': '#ff9896',
        'NN+SA': '#c5b0d5',
        'NN+2-Opt+BitFlip+SA': '#c49c94',
        'PLNE': '#8c564b',
        'PLNE Litterature': '#9467bd',
        'PLNE Gurobi': '#e377c2'
    }


def get_algorithms(mode):
    """ Returns a dictionary of algorithm wrappers """
    def run_algo(func, inst, *args, **kwargs):
        start = time.time()
        # Inject time limits
        if 'max_time_sec' in kwargs: kwargs['max_time_sec'] = TIME_CUTOFF
        if 'time_limit' in kwargs: kwargs['time_limit'] = TIME_CUTOFF

        try:
            ret = func(inst, *args, **kwargs)
            if ret is None or ret[0] is None:
                return -float('inf'), time.time() - start
            tour, items = ret
        except Exception:
            return -float('inf'), time.time() - start
            
        time_elapsed = time.time() - start
        
        if mode == 'kctsp':
            score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP)
        else:
            score = inst.evaluate_ttp(tour, items)
        return score, time_elapsed

    algos = {}

    # 1. Random
    algos['Random'] = lambda inst: run_algo(ttp_algorithms.solve_random_tour, inst)

    # 2. NN
    def algo_nn(inst):
        tour = ttp_algorithms.nearest_neighbor_tour(inst)
        _, items = ttp_algorithms.solve_items_dist_profit_weight_ratio(inst, tour)
        return (tour, items)
    algos['NN'] = lambda inst: run_algo(algo_nn, inst)

    # 3. NN + 2-Opt + Distance P/W Ratio
    def algo_nn_2opt(inst):
        t_start = time.time()
        tour = ttp_algorithms.nearest_neighbor_tour(inst)
        elapsed = time.time() - t_start
        t_remaining = max(0.1, TIME_CUTOFF - elapsed)
        tour = ttp_algorithms.get_2opt_tour(inst, tour, max_time_sec=t_remaining)
        _, items = ttp_algorithms.solve_items_dist_profit_weight_ratio(inst, tour)
        t_total = time.time() - t_start
        score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP) if mode == 'kctsp' else inst.evaluate_ttp(tour, items)
        return score, t_total
    algos['NN+2-Opt (NN then rest)'] = algo_nn_2opt

    # 4. NN + 2-Opt + Distance P/W Ratio + BitFlip
    def algo_nn_2opt_bitflip(inst):
        t_start = time.time()
        tour = ttp_algorithms.nearest_neighbor_tour(inst)
        elapsed = time.time() - t_start
        t_remaining = max(0.2, TIME_CUTOFF - elapsed)
        
        time_2opt = t_remaining / 2
        tour = ttp_algorithms.get_2opt_tour(inst, tour, max_time_sec=time_2opt)
        _, items = ttp_algorithms.solve_items_dist_profit_weight_ratio(inst, tour)
        
        elapsed = time.time() - t_start
        time_bitflip = max(0.1, TIME_CUTOFF - elapsed)
        tour, items = ttp_algorithms.solve_bitflip_packing(
            inst, tour, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=time_bitflip
        )
        t_total = time.time() - t_start
        score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP) if mode == 'kctsp' else inst.evaluate_ttp(tour, items)
        return score, t_total
    algos['NN+2-Opt+BitFlip (NN then 50/50)'] = algo_nn_2opt_bitflip

    # 5. NN + SA
    def algo_nn_sa(inst):
        t_start = time.time()
        tour = ttp_algorithms.nearest_neighbor_tour(inst)
        _, items = ttp_algorithms.solve_items_dist_profit_weight_ratio(inst, tour)
        # SA runs fixed iterations
        tour, items = ttp_algorithms.solve_with_sa(
            inst, initial_tour=tour, initial_items=items,
            iterations=10000, T_start=100.0, T_end=0.01, verbose=False, # varying these parameters can make a difference
            algo_type=mode, Kw=KW_KCTSP
        )
        t_total = time.time() - t_start
        score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP) if mode == 'kctsp' else inst.evaluate_ttp(tour, items)
        return score, t_total
    algos['NN+SA (NN then SA)'] = algo_nn_sa
    
    # 6. Full Pipeline (NN + 2-Opt + BitFlip + SA)
    def algo_full_pipeline(inst):
        t_start = time.time()
        tour = ttp_algorithms.nearest_neighbor_tour(inst)
        elapsed = time.time() - t_start
        t_remaining = max(0.3, TIME_CUTOFF - elapsed)
        
        time_2opt = t_remaining * 0.25
        tour = ttp_algorithms.get_2opt_tour(inst, tour, max_time_sec=time_2opt)
        _, items = ttp_algorithms.solve_items_dist_profit_weight_ratio(inst, tour)
        
        elapsed = time.time() - t_start
        time_bitflip = max(0.1, (TIME_CUTOFF - elapsed) * 0.5)
        tour, items = ttp_algorithms.solve_bitflip_packing(inst, tour, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=time_bitflip)
        
        tour, items = ttp_algorithms.solve_with_sa(
            inst, initial_tour=tour, initial_items=items,
            iterations=10000, T_start=100.0, T_end=0.01, verbose=False,
            algo_type=mode, Kw=KW_KCTSP
        )
        t_total = time.time() - t_start
        score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP) if mode == 'kctsp' else inst.evaluate_ttp(tour, items)
        return score, t_total
    algos['NN+2-Opt+BitFlip+SA (25/25/50)'] = algo_full_pipeline
    
    if mode == 'kctsp':
        # 7. PLNE (PuLP default)
        algos['PLNE'] = lambda inst: run_algo(ttp_algorithms.solve_kctsp_pulp, inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, verbose=False)

        # 7.5 PLNE Litterature
        algos['PLNE Litterature'] = lambda inst: run_algo(ttp_algorithms.solve_kctsp_pulp_literature, inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, verbose=False)
        
        # 8. PLNE Gurobi
        def algo_gurobi(inst):
            start = time.time()
            try:
                tour, items = ttp_algorithms.solve_kctsp_pulp(inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, verbose=False, solver='GUROBI')
                if tour is None or items is None:
                    return -float('inf'), time.time() - start
                time_elapsed = time.time() - start
                score = inst.evaluate_kctsp(tour, items, Kw=KW_KCTSP)
                return score, time_elapsed
            except Exception:
                return None, None # Marker for license fail
        algos['PLNE Gurobi'] = algo_gurobi

    return algos


def get_instance_file(n_cities, n_items, iteration):
    """ Returns path to an instance file. Generates it if it doesn't exist """
    # max_items = max(2, int(np.ceil(n_items / (n_cities - 1)))) if n_cities > 1 else n_items
    max_items = n_items
    filename = os.path.join(DIRS["instances"], f"inst_c{n_cities}_i{n_items}_iter{iteration}.ttp")
    if not os.path.exists(filename):
        TTPGenerator.generate_file(filename, n_cities, n_items, max_items_per_city=max_items)
    return filename


def run_experiment(experiment_name, mode, varying_param, fixed_param_val, is_varying_cities, experiment_num):
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"{Fore.CYAN}Running: {experiment_name} ({mode.upper()})")
    print(f"{Fore.CYAN}{'='*80}{Style.RESET_ALL}")
    
    algorithms = get_algorithms(mode)
    active_algos = {name: True for name in algorithms}
    
    # Storage for results
    results_data = {
        "experiment_name": experiment_name,
        "mode": mode,
        "varying_param": varying_param,
        "is_varying_cities": is_varying_cities,
        "stats": {name: {'x': [], 'mean': [], '25%': [], '75%': [], 'time_mean': [], 'time_25%': [], 'time_75%': []} for name in algorithms}
    }
    
    for idx, size in enumerate(SIZES):
        n_cities = int(size if is_varying_cities else fixed_param_val)
        n_items = int(fixed_param_val if is_varying_cities else size)
        
        if not any(active_algos.values()):
            print(f"\n{Fore.RED}All algorithms timed out. Stopping batch.{Style.RESET_ALL}")
            break

        print(f"\n{Fore.YELLOW}[{experiment_num * len(SIZES) + idx + 1}/{4 * len(SIZES)}] {n_cities:3d} cities, {n_items:4d} items{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{'-'*80}{Style.RESET_ALL}")
        
        # Pre-generate or ensure existence of all instances for this size
        instance_files = []
        for i in range(ITERATIONS_PER_CONFIG):
            instance_files.append(get_instance_file(n_cities, n_items, i))

        for algo_name, algo_func in algorithms.items():
            if not active_algos[algo_name]:
                continue

            run_scores = []
            run_times = []
            
            for i, filename in enumerate(instance_files):
                print(f"\r  {Fore.WHITE}{algo_name:30s}{Style.RESET_ALL} [{i+1}/{ITERATIONS_PER_CONFIG}]...", end="", flush=True)
                
                instance = TTPInstance(filename)
                
                try:
                    s, t = algo_func(instance)
                    
                    if s is None and t is None:
                        print(f"\r  {Fore.WHITE}{algo_name:30s}{Style.RESET_ALL} {Fore.MAGENTA}[LICENSE LIMIT]{Style.RESET_ALL}")
                        active_algos[algo_name] = False
                        break
                        
                    run_scores.append(s)
                    run_times.append(t)
                except Exception as e:
                    run_scores.append(-float('inf'))
                    run_times.append(0)

            if not active_algos[algo_name]:
                continue
            
            avg_time = float(np.mean(run_times))
            avg_score = float(np.mean(run_scores))
            
            # numpy -> python for JSON
            stats = results_data["stats"][algo_name]
            stats['x'].append(int(size))
            stats['mean'].append(avg_score)
            stats['25%'].append(float(np.percentile(run_scores, 25)))
            stats['75%'].append(float(np.percentile(run_scores, 75)))
            stats['time_mean'].append(avg_time)
            stats['time_25%'].append(float(np.percentile(run_times, 25)))
            stats['time_75%'].append(float(np.percentile(run_times, 75)))
            
            # Timeout check
            if avg_time > TIME_CUTOFF:
                status = f"{Fore.RED}[TIMEOUT] {Style.RESET_ALL}"
                print(f"\r  {Fore.WHITE}{algo_name:30s}{Style.RESET_ALL} {status} Time: {avg_time:6.2f}s | Score: {avg_score:10.2f}")
                active_algos[algo_name] = False
            else:
                status = f"{Fore.GREEN}[   OK   ]{Style.RESET_ALL}"
                print(f"\r  {Fore.WHITE}{algo_name:30s}{Style.RESET_ALL} {status} Time: {avg_time:6.2f}s | Score: {avg_score:10.2f}")

    # Save Results
    safe_name = experiment_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    json_path = os.path.join(DIRS["results"], f"{safe_name}_{mode}.json")
    with open(json_path, 'w') as f:
        json.dump(results_data, f, indent=4)
    print(f"\n{Fore.CYAN}Results saved to {json_path}{Style.RESET_ALL}")


def run_all_benchmarks():
    print("=== TTP/KCTSP Large Scale Benchmark (Run Mode) ===")
    print(f"Sizes to test: {SIZES}")
    
    # 1. KCTSP: Vary Cities
    run_experiment("Varying Cities (Items=10)", 'kctsp', varying_param='cities', fixed_param_val=FIXED_COUNT, is_varying_cities=True, experiment_num=0)
    
    # 2. KCTSP: Vary Items
    run_experiment("Varying Items (Cities=10)", 'kctsp', varying_param='items', fixed_param_val=FIXED_COUNT, is_varying_cities=False, experiment_num=1)
    
    # 3. TTP: Vary Cities
    run_experiment("Varying Cities (Items=10)", 'ttp', varying_param='cities', fixed_param_val=FIXED_COUNT, is_varying_cities=True, experiment_num=2)
    
    # 4. TTP: Vary Items
    run_experiment("Varying Items (Cities=10)", 'ttp', varying_param='items', fixed_param_val=FIXED_COUNT, is_varying_cities=False, experiment_num=3)
# --- PLOTTING ---


def plot_json_file(filepath):
    print(f"Plotting {filepath}...")
    with open(filepath, 'r') as f:
        data = json.load(f)
        
    experiment_name = data["experiment_name"]
    mode = data["mode"]
    stats = data["stats"]
    is_varying_cities = data["is_varying_cities"]
    
    xlabel = "Number of Cities (Log Scale)" if is_varying_cities else "Number of Items (Log Scale)"
    ylabel = f"Objective Score ({mode.upper()})"
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12))
    
    fig.suptitle(f"{experiment_name}\nBenchmark Results", fontsize=20, weight='bold')
    
    color_map = get_algorithm_color_map()
    line_styles = ['-', '--', '-.', ':']
    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'h']
    
    # Track min/max for limits based on plotted percentiles
    min_val_plotted = float('inf')
    max_val_plotted = -float('inf')
    
    # 1. Score Quality Plot
    idx = 0
    for algo_name, d in stats.items():
        x = d['x']
        y = d['mean']
        y25 = d['25%']
        y75 = d['75%']
        
        if not x: continue
        
        current_min = min(y25)
        current_max = max(y75)
        if current_min < min_val_plotted and current_min != -float('inf'):
            min_val_plotted = current_min
        if current_max > max_val_plotted:
            max_val_plotted = current_max
        
        base_name = algo_name.split(' (')[0]
        color = color_map.get(base_name, '#7f7f7f')
        linestyle = line_styles[idx % len(line_styles)]
        marker = markers[idx % len(markers)]
        idx += 1
        
        ax1.plot(x, y, marker=marker, label=algo_name, color=color, linewidth=2, linestyle=linestyle, markersize=7, alpha=0.9)
        ax1.fill_between(x, y25, y75, color=color, alpha=0.15)

    ax1.set_title("Score Quality\n(Solid Line: Mean)", fontsize=14)
    ax1.set_xlabel(xlabel, fontsize=12)
    ax1.set_ylabel(ylabel, fontsize=12)
    ax1.set_xscale('log')
    ax1.set_yscale('linear')
    
    # Calculate Limits with Padding
    if min_val_plotted != float('inf') and max_val_plotted != -float('inf'):
        val_range = max_val_plotted - min_val_plotted
        if val_range == 0: val_range = 1.0
        padding = val_range * 0.05
        ax1.set_ylim(min_val_plotted - padding, max_val_plotted + padding)
    
    ax1.grid(True, which="major", ls="-", alpha=0.4)
    ax1.grid(True, which="minor", ls=":", alpha=0.2)
    
    handles, labels = ax1.get_legend_handles_labels()
    handles.append(Patch(facecolor='gray', alpha=0.2, label='25th-75th Percentile Range')) # to explain shaded regions
    ax1.legend(handles=handles, loc='best', fontsize=10, framealpha=0.8, shadow=True)
    
    ax1.xaxis.set_major_formatter(ScalarFormatter())
    ax1.ticklabel_format(style='plain', axis='x')

    # 2. Execution Time Plot
    idx = 0
    for algo_name, d in stats.items():
        x = d['x']
        y = d['time_mean']
        if not x: continue
        
        base_name = algo_name.split(' (')[0]
        color = color_map.get(base_name, '#7f7f7f')
        linestyle = line_styles[idx % len(line_styles)]
        marker = markers[idx % len(markers)]
        idx += 1

        ax2.plot(x, y, marker=marker, linestyle=linestyle, label=algo_name, color=color, linewidth=2, markersize=7, alpha=0.9)
        ax2.fill_between(x, d['time_25%'], d['time_75%'], color=color, alpha=0.15)
        
        if any(t > TIME_CUTOFF for t in y):
            ax2.scatter(x[-1], y[-1], c='red', marker='x', zorder=10, s=100)

    ax2.axhline(y=TIME_CUTOFF, color='r', linestyle=':', linewidth=2, label=f'Cutoff ({TIME_CUTOFF}s)')
    plne_text = " and PLNE)" if 'PLNE' in stats else ")"
    ax2.set_title(f"Execution Time\n(Solid Line: Mean | Limit of {TIME_CUTOFF}s for all iterative algorithms{plne_text}", fontsize=14)
    ax2.set_xlabel(xlabel, fontsize=12)
    ax2.set_ylabel("Time (seconds)", fontsize=12)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    
    ax2.grid(True, which="major", ls="-", alpha=0.4)
    ax2.grid(True, which="minor", ls=":", alpha=0.2)
    
    # Legend for Time
    handles_t, labels_t = ax2.get_legend_handles_labels()
    handles_t.append(Patch(facecolor='gray', alpha=0.2, label='25th-75th Percentile Range'))
    ax2.legend(handles=handles_t, loc='best', fontsize=10, framealpha=0.8, shadow=True)
    
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    ax2.ticklabel_format(style='plain', axis='x')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    safe_name = os.path.basename(filepath).replace(".json", ".png")
    out_file = os.path.join(DIRS["plots"], safe_name)
    plt.savefig(out_file)
    print(f"Saved plot to {out_file}")
    plt.close()


def plot_all_results():
    print("=== Generating Plots from Saved Results ===")
    pattern = os.path.join(DIRS["results"], "*.json")
    files = glob.glob(pattern)
    
    if not files:
        print(f"{Fore.RED}No result files found in {DIRS['results']}{Style.RESET_ALL}")
        return
        
    for f in files:
        plot_json_file(f)



if __name__ == "__main__":
    ensure_directories()
    
    parser = argparse.ArgumentParser(description="TTP/KCTSP Benchmark Suite")
    parser.add_argument("action", choices=["run", "plot"], help="Action to perform")
    
    args = parser.parse_args()
    
    if args.action == "run":
        run_all_benchmarks()
    elif args.action == "plot":
        plot_all_results()