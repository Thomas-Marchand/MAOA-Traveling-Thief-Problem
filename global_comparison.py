import time
import os
import json
import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, LogLocator
from matplotlib.patches import Patch
from colorama import Fore, Style, init

init(autoreset=True)

from ttp_instance import TTPInstance
from ttp_generator import TTPGenerator
import ttp_algorithms

# --- CONFIGURATION ---
ITERATIONS = 3
TIME_LIMIT = 1.0
KW_KCTSP = 0.00000001
TIMEOUT_THRESHOLD = 1.1

DIRS = {
    "instances": "benchmark_new/instances",
    "results": "benchmark_new/results",
    "plots": "benchmark_new/plots"
}

# --- EXPERIMENT PARAMETERS ---
SIZES_VARIABLE = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
FIXED_VAL = 100

SCENARIOS = {
    "KCTSP_VarCities": {"mode": "kctsp", "vary": "cities", "fixed_items": FIXED_VAL},
    "KCTSP_VarItems":  {"mode": "kctsp", "vary": "items",  "fixed_cities": FIXED_VAL},
    "TTP_VarCities":   {"mode": "ttp",   "vary": "cities", "fixed_items": FIXED_VAL},
    "TTP_VarItems":    {"mode": "ttp",   "vary": "items",  "fixed_cities": FIXED_VAL},
}

def ensure_directories():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)

def get_instance_path(n_cities, n_items, iteration):
    filename = f"bench_c{n_cities}_i{n_items}_it{iteration}.ttp"
    return os.path.join(DIRS["instances"], filename)

def generate_instances_if_needed(n_cities, n_items):
    for i in range(ITERATIONS):
        path = get_instance_path(n_cities, n_items, i)
        if not os.path.exists(path):
            TTPGenerator.generate_file(path, n_cities, n_items, max_items_per_city=n_items)

# --- ALGORITHM DEFINITIONS ---

def get_algorithms(mode):
    """
    Returns a dictionary of algorithms based on the mode (kctsp/ttp).
    """
    algos = {}

    def score(inst, t, i):
        if mode == 'kctsp': return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP)
        return inst.evaluate_ttp(t, i)

    # 1. Glouton (NN & Dist P/W)
    def algo_glouton(inst):
        s = time.time()
        t = ttp_algorithms.tour_nearest_neighbor(inst)
        items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
        return score(inst, t, items), time.time() - s
    algos['Glouton (NN + Dist P/W)'] = algo_glouton

    # 2. Itératif (Strip & Dist P/W -> BitFlip)
    def algo_iter_strip(inst):
        s = time.time()
        budget = max(0.01, TIME_LIMIT - (time.time() - s))
        
        t = ttp_algorithms.tour_strip(inst)
        items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
        
        # BitFlip with remaining time
        budget = max(0.01, TIME_LIMIT - (time.time() - s))
        items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=budget)
        
        return score(inst, t, items), time.time() - s
    algos['Iteratif (Strip + BitFlip)'] = algo_iter_strip

    # 3. Itératif (50% Constr/LS + SA)
    def algo_iter_sa(inst):
        s = time.time()
        
        # 50% Time Budget for Construction + Local Search
        limit_phase1 = TIME_LIMIT * 0.5
        
        # Construction (NN)
        t = ttp_algorithms.tour_nearest_neighbor(inst)
        
        # LS (2-Opt) - give it some of Phase 1 budget
        rem_p1 = max(0.01, limit_phase1 - (time.time() - s))
        t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem_p1 * 0.4)
        
        # Items (Dist P/W)
        items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
        
        # LS (BitFlip) - give it rest of Phase 1 budget
        rem_p1 = max(0.01, limit_phase1 - (time.time() - s))
        items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem_p1)
        
        # SA - 50% Time Budget (Remaining total time)
        rem_total = max(0.01, TIME_LIMIT - (time.time() - s))
        t, items = ttp_algorithms.solve_sa(inst, t, list(items), max_time_sec=rem_total, algo_type=mode, Kw=KW_KCTSP, verbose=False)
        
        return score(inst, t, items), time.time() - s
    algos['Iteratif (Combo + SA)'] = algo_iter_sa

    # 4. PLNE (Gurobi) - Only for KCTSP
    if mode == 'kctsp':
        def algo_plne(inst):
            # if inst.dimension > 20: return None, TIME_LIMIT * 1.5
            
            s = time.time()
            try:
                t, i = ttp_algorithms.solve_kctsp_pulp(inst, Kw=KW_KCTSP, time_limit=60, solver='GUROBI', verbose=False) # large time limit to let it naturally timeout
                if t is None: 
                    return None, time.time() - s
                return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP), time.time() - s
            except Exception:
                return None, time.time() - s
        algos['PLNE (Gurobi)'] = algo_plne

    return algos

# --- EXECUTION ---

def run_scenario(name, config):
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"SCENARIO: {name} [{config['mode'].upper()}]")
    print(f"{'='*80}{Style.RESET_ALL}")

    mode = config['mode']
    vary = config['vary']
    
    # Determine the list of (cities, items) tuples to run
    run_list = []
    for val in SIZES_VARIABLE:
        if vary == 'cities':
            run_list.append((val, config['fixed_items']))
        else:
            run_list.append((config['fixed_cities'], val))

    algos = get_algorithms(mode)
    results = {
        "scenario": name,
        "mode": mode,
        "vary": vary,
        "x_values": SIZES_VARIABLE,
        "stats": {algo: {
            "mean_obj": [], "obj_min": [], "obj_max": [], 
            "mean_time": [], "time_min": [], "time_max": [], 
            "timeouts": []
        } for algo in algos}
    }

    skipped_algos = set()

    for n_cities, n_items in run_list:
        current_x = n_cities if vary == 'cities' else n_items
        print(f"\n{Fore.YELLOW}>>> Size: {n_cities} cities, {n_items} items{Style.RESET_ALL}")

        generate_instances_if_needed(n_cities, n_items)

        for algo_name, algo_func in algos.items():
            if algo_name in skipped_algos:
                for key in results["stats"][algo_name]:
                    results["stats"][algo_name][key].append(None)
                continue

            objs = []
            times = []
            
            print(f"  {algo_name:30s} : ", end="", flush=True)

            for i in range(ITERATIONS):
                inst = TTPInstance(get_instance_path(n_cities, n_items, i))
                
                # Run Algorithm
                obj, t = algo_func(inst)
                
                # Handle Failure/Timeout
                if obj is None:
                    t = TIME_LIMIT * 1.5 # Penalty for average calculation
                elif t > TIME_LIMIT * TIMEOUT_THRESHOLD:
                    pass 
                
                if obj is not None: objs.append(obj)
                times.append(t)
                print(".", end="", flush=True)

            # Analyze batch - EXPLICIT CASTING TO PYTHON TYPES HERE
            mean_time = float(np.mean(times))
            mean_obj = float(np.mean(objs)) if objs else None
            
            # Decision Logic
            should_skip = (mean_obj is None) or (mean_time > TIME_LIMIT * TIMEOUT_THRESHOLD)

            if should_skip:
                skipped_algos.add(algo_name)
                symbol = f"{Fore.RED}[FAIL/TIMEOUT]{Style.RESET_ALL}"
            else:
                symbol = f"{Fore.GREEN}[OK]{Style.RESET_ALL}"

            # Store stats (Explicit casting prevents JSON errors)
            stats = results["stats"][algo_name]
            stats["mean_obj"].append(mean_obj)
            stats["obj_min"].append(float(np.min(objs)) if objs else None)
            stats["obj_max"].append(float(np.max(objs)) if objs else None)
            
            stats["mean_time"].append(mean_time)
            stats["time_min"].append(float(np.min(times)))
            stats["time_max"].append(float(np.max(times)))
            stats["timeouts"].append(bool(should_skip)) # Cast numpy.bool_ to python bool

            val_str = f"{mean_obj:.1f}" if mean_obj is not None else "None"
            print(f" {symbol} Avg Score: {val_str} | Time: {mean_time:.3f}s")

    # Save Results
    out_file = os.path.join(DIRS["results"], f"{name}.json")
    with open(out_file, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Saved results to {out_file}")

# --- PLOTTING ---

STYLES = {
    'Glouton (NN + Dist P/W)':  {'c': '#1f77b4', 'm': 'o', 'ls': '-'}, # Blue
    'Iteratif (Strip + BitFlip)':  {'c': '#ff7f0e', 'm': 's', 'ls': '--'}, # Orange
    'Iteratif (Combo + SA)':    {'c': '#2ca02c', 'm': '^', 'ls': '-.'}, # Green
    'PLNE (Gurobi)':               {'c': '#d62728', 'm': 'D', 'ls': ':'},  # Red
}

def plot_scenario(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    name = data['scenario']
    vary = data['vary']
    stats = data['stats']
    x_vals = data['x_values']
    mode = data['mode']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Shift logic for objective scores
    all_obj = []
    for algo, d in stats.items():
        for v in d['mean_obj']:
            if v is not None:
                all_obj.append(v)
    
    shift = 0
    if mode in ['ttp', 'kctsp'] and all_obj:
        shift = -min(all_obj)
    
    shift_text = f'Shifted by +{shift:.2e}'
    
    for algo, d in stats.items():
        d['mean_obj'] = [v + shift if v is not None else None for v in d['mean_obj']]
        d['obj_min'] = [v + shift if v is not None else None for v in d['obj_min']]
        d['obj_max'] = [v + shift if v is not None else None for v in d['obj_max']]
    
    title_var = "Number of Cities" if vary == 'cities' else "Number of Items"
    fig.suptitle(f"Scenario: {name} (Limit: {TIME_LIMIT}s)", fontsize=14, fontweight='bold')

    # Iterate Algos
    for algo, d in stats.items():
        st = STYLES.get(algo, {'c': 'gray', 'm': 'x', 'ls': '-'})
        
        # Filter valid data
        valid_idxs = [i for i, v in enumerate(d['mean_obj']) if v is not None]
        if not valid_idxs: continue
        
        x = [x_vals[i] for i in valid_idxs]
        
        # --- AX1: SCORE ---
        y_obj = [d['mean_obj'][i] for i in valid_idxs]
        y_min = [d['obj_min'][i] for i in valid_idxs]
        y_max = [d['obj_max'][i] for i in valid_idxs]
        
        ax1.plot(x, y_obj, label=algo, color=st['c'], marker=st['m'], linestyle=st['ls'], linewidth=2)
        ax1.fill_between(x, y_min, y_max, color=st['c'], alpha=0.1)

        # --- AX2: TIME ---
        y_time = [d['mean_time'][i] for i in valid_idxs]
        y_tmin = [d['time_min'][i] for i in valid_idxs]
        y_tmax = [d['time_max'][i] for i in valid_idxs]
        timeouts = [d['timeouts'][i] for i in valid_idxs]
        
        # Main line
        ax2.plot(x, y_time, label=algo, color=st['c'], marker=st['m'], linestyle=st['ls'], linewidth=2)
        ax2.fill_between(x, y_tmin, y_tmax, color=st['c'], alpha=0.1)
        
        # Red Cross for Timeouts/Failures
        for i, val in enumerate(timeouts):
            if val:
                ax2.scatter(x[i], y_time[i], color='red', marker='x', s=100, zorder=10, linewidth=2.5)

    # AX1 Config
    ax1.set_xlabel(title_var)
    ax1.set_ylabel("Objective Score")
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.grid(True, which="both", alpha=0.3)
    ax1.xaxis.set_major_formatter(ScalarFormatter())
    ax1.legend()
    
    if shift_text:
        ax1.text(0.02, 0.98, shift_text, transform=ax1.transAxes, verticalalignment='top', fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # AX2 Config
    ax2.set_xlabel(title_var)
    ax2.set_ylabel("Execution Time (s)")
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(True, which="both", alpha=0.3)
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    
    # Time Limit Line
    ax2.axhline(y=TIME_LIMIT, color='red', linestyle='-', linewidth=2, alpha=0.5, label=f"Limit ({TIME_LIMIT}s)")
    
    # Legend for Timeout
    handles, labels = ax2.get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color='red', marker='x', linestyle='None', markersize=10, markeredgewidth=2.5, label='Timeout/Fail'))
    ax2.legend(handles=handles)

    plt.tight_layout()
    out_img = os.path.join(DIRS["plots"], f"{name}.png")
    plt.savefig(out_img, dpi=150)
    plt.close()
    print(f"Generated plot: {out_img}")

# --- MAIN ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'plot', 'all'], default='all', nargs='?')
    args = parser.parse_args()

    ensure_directories()

    if args.action in ['run', 'all']:
        for name, config in SCENARIOS.items():
            run_scenario(name, config)

    if args.action in ['plot', 'all']:
        json_files = glob.glob(os.path.join(DIRS["results"], "*.json"))
        for jf in json_files:
            plot_scenario(jf)