import time
import os
import json
import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, FormatStrFormatter
from colorama import Fore, Style, init

init(autoreset=True)

from ttp_instance import TTPInstance
from ttp_generator import TTPGenerator
import ttp_algorithms

# --- CONFIGURATION ---
ITERATIONS_PER_CONFIG = 5
KW_KCTSP = 0.1
TIME_CUTOFF = 1.0  # Time limit for most algorithms (timeout threshold)
SA_SET_TIME = 0.5  # Fixed time budget for Scenario 4 (SA experiments)
TIMEOUT_THRESHOLD = 1.1  # If algorithm takes > x times of TIME_CUTOFF, skip on larger instances
FIXED_ITEMS_RATIO = 1 # Items = Cities * 1

DIRS = {
    "instances": "benchmark2/instances",
    "results": "benchmark2/detailed_results",
    "plots": "benchmark2/detailed_plots"
}

# --- HARDCODED SIZES FOR EACH SCENARIO ---
SCENARIO_SIZES = {
    "1.1": [5, 6, 7, 8, 9, 10, 15, 20, 50, 100, 200, 500, 1000, 2000],
    "1.2": [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    "2.1": [100, 500, 1000],
    "2.2": [100, 500, 1000],
    "3.1": [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20],
    "4.1": [50, 100, 200],
    "5.1_small": [4, 6, 8],
    "5.1_medium": [50, 100, 200],
    "5.1_large": [200, 500, 1000],
    "5.1_xlarge": [2000, 5000],
}

# --- PLOT METADATA ---
SCENARIO_META = {
    "1.1": {
        "title": "Impact of Heuristics on Tour Distance",
        "subtitle": "Comparing Random selection vs Others (No items)"
    },
    "1.2": {
        "title": "Impact of Initial Tour on 2-Opt Performance",
        "subtitle": f"Does a good initial tour (NN) speed up or improve local search (2-Opt)? [TIME LIMIT: {TIME_CUTOFF}s]"
    },
    "2.1": {
        "title": "Heuristic Packing Impact (Distance P/W Ratio)",
        "subtitle": "Comparing naive P/W ratio packing vs Distance-aware P/W packing"
    },
    "2.2": {
        "title": "Impact of Initialization on BitFlip Packing",
        "subtitle": "Does starting with good items (Distance P/W Ratio) improve the final result of BitFlip Packing?"
    },
    "3.1": {
        "title": "Exact Resolution: PLNE Performance",
        "subtitle": f"Comparison of Solvers (CBC vs Gurobi) on small instances [TIME LIMIT: {TIME_CUTOFF}s]"
    },
    "4.1": {
        "title": "Simulated Annealing Initialization Impact",
        "subtitle": f"Performance of SA when starting from Random vs Optimized solutions [SET TIME: {SA_SET_TIME}s]"
    },
    "5.1": {
        "title": "Global Algorithm Comparison",
        "subtitle": "Summary of all major approaches: Exact vs Heuristic vs Metaheuristic"
    },
    "5.1_small": {
        "title": "Global Algorithm Comparison (Small Instances)",
        "subtitle": "All approaches including Brute Force - 4 to 9 cities"
    },
    "5.1_medium": {
        "title": "Global Algorithm Comparison (Medium Instances)",
        "subtitle": "Heuristics and Metaheuristics - 20 to 100 cities"
    },
    "5.1_large": {
        "title": "Global Algorithm Comparison (Large Instances)",
        "subtitle": "Scalability test - 200 to 1000 cities"
    },
    "5.1_xlarge": {
        "title": "Global Algorithm Comparison (Extra Large Instances)",
        "subtitle": "Extreme scalability test - 2000 to 10000 cities"
    }
}

def ensure_directories():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)

def get_instance_file(n_cities, n_items, iteration):
    """ Returns path to an instance file. Generates it if it doesn't exist """
    filename = os.path.join(DIRS["instances"], f"detailed_c{n_cities}_i{n_items}_iter{iteration}.ttp")
    if not os.path.exists(filename):
        TTPGenerator.generate_file(filename, n_cities, n_items, max_items_per_city=n_items)
    return filename

# --- ALGORITHM DEFINITIONS ---

def get_scenario_algorithms(scenario_id, mode='ttp'):
    algos = {}

    # Helper: ensure consistent result format
    def run_safe(func, inst, budget=TIME_CUTOFF):
        start = time.time()
        try:
            res = func(inst, max_time_sec=budget)
            elapsed = time.time() - start
            return res, elapsed
        except Exception:
            return None, time.time() - start

    # --- SCENARIO 1: Tour Selection (Distance) ---
    if scenario_id.startswith('1'):
        # 1.1 NN Performance
        if scenario_id == '1.1':
            def random_algo(inst):
                s = time.time()
                tour, _ = ttp_algorithms.solve_random(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Random'] = random_algo
            
            def nn_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_nearest_neighbor(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Nearest Neighbor'] = nn_algo

            def strip_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_strip(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Strip'] = strip_algo
            
            def z_order_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_z_order(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Z-Order'] = z_order_algo

            def far_insertion_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_farthest_insertion(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Farthest Insertion'] = far_insertion_algo

            def held_karp_algo(inst):
                if inst.dimension >= 16: return None, 0
                s = time.time()
                tour = ttp_algorithms.tour_held_karp(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Held-Karp'] = held_karp_algo

            def brute_force_algo(inst):
                if inst.dimension >= 11: return None, 0
                s = time.time()
                tour = ttp_algorithms.tour_brute_force(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Brute Force'] = brute_force_algo
        
        # 1.2 Impact on 2-Opt
        elif scenario_id == '1.2':
            def random_algo(inst):
                s = time.time()
                tour, _ = ttp_algorithms.solve_random(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Random'] = random_algo
            
            def nn_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_nearest_neighbor(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Nearest Neighbor'] = nn_algo
            
            def strip_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_strip(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Strip'] = strip_algo
            
            def z_order_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_z_order(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Z-Order'] = z_order_algo

            def far_insertion_algo(inst):
                s = time.time()
                tour = ttp_algorithms.tour_farthest_insertion(inst)
                dist = inst.tour_dist(tour)
                return dist, time.time() - s
            algos['Farthest Insertion'] = far_insertion_algo
            
            
            def random_2opt(inst):
                s = time.time()
                t, _ = ttp_algorithms.solve_random(inst)
                rem = max(0.01, TIME_CUTOFF - (time.time() - s))
                t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem)
                return inst.tour_dist(t), time.time() - s
            algos['Random -> 2-Opt'] = random_2opt

            def nn_2opt(inst):
                s = time.time()
                t = ttp_algorithms.tour_nearest_neighbor(inst)
                rem = max(0.01, TIME_CUTOFF - (time.time() - s))
                t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem)
                return inst.tour_dist(t), time.time() - s
            algos['Nearest Neighbor -> 2-Opt'] = nn_2opt

            def strip_2opt(inst):
                s = time.time()
                t = ttp_algorithms.tour_strip(inst)
                rem = max(0.01, TIME_CUTOFF - (time.time() - s))
                t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem)
                return inst.tour_dist(t), time.time() - s
            algos['Strip -> 2-Opt'] = strip_2opt

            def z_order_2opt(inst):
                s = time.time()
                t = ttp_algorithms.tour_z_order(inst)
                rem = max(0.01, TIME_CUTOFF - (time.time() - s))
                t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem)
                return inst.tour_dist(t), time.time() - s
            algos['Z-Order -> 2-Opt'] = z_order_2opt

            def far_insertion_2opt(inst):
                s = time.time()
                t = ttp_algorithms.tour_farthest_insertion(inst)
                rem = max(0.01, TIME_CUTOFF - (time.time() - s))
                t = ttp_algorithms.tour_2opt(inst, t, max_time_sec=rem)
                return inst.tour_dist(t), time.time() - s
            algos['Farthest Insertion -> 2-Opt'] = far_insertion_2opt

    # --- SCENARIO 2: Item Selection ---
    elif scenario_id.startswith('2'):
        def calc_score(inst, t, i):
            if mode == 'kctsp': return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP)
            return inst.evaluate_ttp(t, i)

        # 2.1 Packing Strategy Impact
        if scenario_id == '2.1':
            def run_strat(inst, tour_func, item_type):
                s = time.time()
                t = tour_func(inst)
                if isinstance(t, tuple): t = t[0]
                
                if item_type == 'pw':
                    items = ttp_algorithms.items_profit_weight_ratio(inst)
                else:
                    items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                return calc_score(inst, t, items), time.time() - s

            algos['Random -> P/W'] = lambda i: run_strat(i, lambda x: ttp_algorithms.solve_random(x), 'pw')
            algos['Random -> Dist P/W'] = lambda i: run_strat(i, lambda x: ttp_algorithms.solve_random(x), 'distpw')
            
            algos['NN -> P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_nearest_neighbor, 'pw')
            algos['NN -> Dist P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_nearest_neighbor, 'distpw')
            
            def get_nn_2opt(x): return ttp_algorithms.tour_2opt(x, ttp_algorithms.tour_nearest_neighbor(x), max_time_sec=TIME_CUTOFF/2)
            algos['NN -> 2Opt -> P/W'] = lambda i: run_strat(i, get_nn_2opt, 'pw')
            algos['NN -> 2Opt -> Dist P/W'] = lambda i: run_strat(i, get_nn_2opt, 'distpw')

            algos['Strip -> P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_strip, 'pw')
            algos['Strip -> Dist P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_strip, 'distpw')
            
            algos['Z-Order -> P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_z_order, 'pw')
            algos['Z-Order -> Dist P/W'] = lambda i: run_strat(i, ttp_algorithms.tour_z_order, 'distpw')

        # 2.2 BitFlip Impact
        elif scenario_id == '2.2':
            def run_bitflip_chain(inst, item_strategy):
                s = time.time()
                t = ttp_algorithms.tour_nearest_neighbor(inst)
                items = set()
                
                if item_strategy == 'pw':
                    items = ttp_algorithms.items_profit_weight_ratio(inst)
                elif item_strategy == 'distpw':
                    items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                
                rem = max(0.5, TIME_CUTOFF - (time.time() - s)) # Ensure budget
                items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem)
                return calc_score(inst, t, items), time.time() - s

            # Baselines
            def nn_no_items(inst):
                s = time.time()
                t = ttp_algorithms.tour_nearest_neighbor(inst)
                return calc_score(inst, t, []), time.time() - s
            algos['NN -> No Items'] = nn_no_items
            
            # def nn_pw(inst):
            #     s = time.time()
            #     t = ttp_algorithms.tour_nearest_neighbor(inst)
            #     items = ttp_algorithms.items_profit_weight_ratio(inst)
            #     return calc_score(inst, t, items), time.time() - s
            # algos['NN -> P/W'] = nn_pw
            
            # def nn_distpw(inst):
            #     s = time.time()
            #     t = ttp_algorithms.tour_nearest_neighbor(inst)
            #     # items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            #     return calc_score(inst, t, items), time.time() - s
            # algos['NN -> Dist P/W'] = nn_distpw


            # BitFlip
            algos['NN -> No Items -> BitFlip'] = lambda i: run_bitflip_chain(i, 'none')
            algos['NN -> P/W -> BitFlip'] = lambda i: run_bitflip_chain(i, 'pw')
            algos['NN -> Dist P/W -> BitFlip'] = lambda i: run_bitflip_chain(i, 'distpw')

            def run_bitflip_chain_strip(inst, item_strategy):
                s = time.time()
                t = ttp_algorithms.tour_strip(inst)
                items = set()
                
                if item_strategy == 'pw':
                    items = ttp_algorithms.items_profit_weight_ratio(inst)
                elif item_strategy == 'distpw':
                    items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                
                rem = max(0.5, TIME_CUTOFF - (time.time() - s)) # Ensure budget
                items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem)
                return calc_score(inst, t, items), time.time() - s

            def run_bitflip_chain_z_order(inst, item_strategy):
                s = time.time()
                t = ttp_algorithms.tour_z_order(inst)
                items = set()
                
                if item_strategy == 'pw':
                    items = ttp_algorithms.items_profit_weight_ratio(inst)
                elif item_strategy == 'distpw':
                    items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                
                rem = max(0.5, TIME_CUTOFF - (time.time() - s)) # Ensure budget
                items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem)
                return calc_score(inst, t, items), time.time() - s

            def run_bitflip_chain_ff(inst, item_strategy):
                s = time.time()
                t = ttp_algorithms.tour_farthest_insertion(inst)
                items = set()
                
                if item_strategy == 'pw':
                    items = ttp_algorithms.items_profit_weight_ratio(inst)
                elif item_strategy == 'distpw':
                    items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                
                rem = max(0.5, TIME_CUTOFF - (time.time() - s)) # Ensure budget
                items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem)
                return calc_score(inst, t, items), time.time() - s
            
            algos['Strip -> Dist P/W -> BitFlip'] = lambda i: run_bitflip_chain_strip(i, 'distpw')
            algos['Z-Order -> Dist P/W -> BitFlip'] = lambda i: run_bitflip_chain_z_order(i, 'distpw')
            algos['FF -> Dist P/W -> BitFlip'] = lambda i: run_bitflip_chain_ff(i, 'distpw')
            algos['FF -> P/W -> BitFlip'] = lambda i: run_bitflip_chain_ff(i, 'pw')

    # --- SCENARIO 3: PLNE ---
    elif scenario_id == '3.1':
        def run_pulp(inst, solver):
            s = time.time()
            try:
                t, i = ttp_algorithms.solve_kctsp_pulp(inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, solver=solver, verbose=False)
                if t is None: return None, time.time() - s
                return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP), time.time() - s
            except: return None, time.time() - s
        
        def run_pulp_literature(inst, solver):
            s = time.time()
            try:
                t, i = ttp_algorithms.solve_kctsp_pulp_literature(inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, solver=solver, verbose=False)
                if t is None: return None, time.time() - s
                return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP), time.time() - s
            except: return None, time.time() - s
        
        algos['PLNE (CBC)'] = lambda i: run_pulp(i, 'CBC')
        algos['PLNE (Gurobi)'] = lambda i: run_pulp(i, 'GUROBI')
        algos['PLNE Literature (CBC)'] = lambda i: run_pulp_literature(i, 'CBC')
        algos['PLNE Literature (Gurobi)'] = lambda i: run_pulp_literature(i, 'GUROBI')

    # --- SCENARIO 4: SA ---
    elif scenario_id == '4.1':
        def calc_score(inst, t, i):
            if mode == 'kctsp': return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP)
            return inst.evaluate_ttp(t, i)

        def run_sa(inst, setup):
            s = time.time()
            # Tour
            if '2Opt' in setup:
                t = ttp_algorithms.tour_2opt(inst, ttp_algorithms.tour_nearest_neighbor(inst), max_time_sec=SA_SET_TIME*0.2)
            elif 'NN' in setup:
                t = ttp_algorithms.tour_nearest_neighbor(inst)
            else:
                t, _ = ttp_algorithms.solve_random(inst) # Pure SA
            
            # Items
            items = set()
            if 'distpw' in setup:
                items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            
            # BitFlip
            if 'BitFlip' in setup:
                rem = max(0.1, (SA_SET_TIME - (time.time() - s)) * 0.3)
                items = ttp_algorithms.items_bitflip(inst, t, list(items), algo_type=mode, Kw=KW_KCTSP, max_time_sec=rem)
            
            # SA with time budget (calibration handled inside solve_sa)
            time_used = time.time() - s
            sa_budget = max(0.01, SA_SET_TIME - time_used)  # Minimum 10ms to avoid edge cases
            
            t, items = ttp_algorithms.solve_sa(inst, t, list(items), max_time_sec=sa_budget, algo_type=mode, Kw=KW_KCTSP, verbose=False)
            
            return calc_score(inst, t, items), time.time() - s

        algos['Simulated Annealing (Pure)'] = lambda i: run_sa(i, 'Random')
        algos['NN -> Dist P/W -> SA'] = lambda i: run_sa(i, 'NN_distpw')
        algos['NN -> 2Opt -> Dist P/W -> SA'] = lambda i: run_sa(i, 'NN_2Opt_distpw')
        algos['NN -> Dist P/W -> BitFlip -> SA'] = lambda i: run_sa(i, 'NN_distpw_BitFlip')
        algos['NN -> 2Opt -> Dist P/W -> BitFlip -> SA'] = lambda i: run_sa(i, 'NN_2Opt_distpw_BitFlip')

    # --- SCENARIO 5: Global ---
    elif scenario_id.startswith('5.1'):
        def calc_score(inst, t, i):
            if mode == 'kctsp': return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP)
            return inst.evaluate_ttp(t, i)

        def random_algo(inst):
            s = time.time()
            tour, items = ttp_algorithms.solve_random(inst)
            return calc_score(inst, tour, items), time.time() - s
        algos['Random'] = random_algo

        # Brute Force (check limit and only for small instances)
        if scenario_id == '5.1_small':
            def run_bf(inst):
                if inst.dimension >= 10: return None, 0 
                s = time.time()
                t, i = ttp_algorithms.solve_brute_force(inst, verbose=False, objective=mode, Kw=KW_KCTSP)
                return calc_score(inst, t, i), time.time() - s
            algos['Brute Force'] = run_bf

            # Held-Karp exact tour (small instances only) with Dist P/W item selection
            def held_karp_distpw(inst):
                if inst.dimension >= 12: return None, 0
                s = time.time()
                t = ttp_algorithms.tour_held_karp(inst)
                items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
                return calc_score(inst, t, items), time.time() - s
            algos['Held-Karp -> Dist P/W'] = held_karp_distpw
        
        def nn_distpw(inst):
            s = time.time()
            t = ttp_algorithms.tour_nearest_neighbor(inst)
            items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            return calc_score(inst, t, items), time.time() - s
        algos['NN -> Dist P/W'] = nn_distpw

        def strip_distpw(inst):
            s = time.time()
            t = ttp_algorithms.tour_strip(inst)
            items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            return calc_score(inst, t, items), time.time() - s
        algos['Strip -> Dist P/W'] = strip_distpw

        def z_order_distpw(inst):
            s = time.time()
            t = ttp_algorithms.tour_z_order(inst)
            items = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            return calc_score(inst, t, items), time.time() - s
        algos['Z-Order -> Dist P/W'] = z_order_distpw

        def run_opt(inst):
            s = time.time()
            t = ttp_algorithms.tour_2opt(inst, ttp_algorithms.tour_nearest_neighbor(inst), max_time_sec=TIME_CUTOFF*0.4)
            i = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            return calc_score(inst, t, i), time.time() - s
        algos['NN -> 2Opt -> Dist P/W'] = run_opt

        def run_bitflip(inst):
            s = time.time()
            t = ttp_algorithms.tour_nearest_neighbor(inst)
            i = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            i = ttp_algorithms.items_bitflip(inst, t, list(i), algo_type=mode, Kw=KW_KCTSP, max_time_sec=TIME_CUTOFF*0.5)
            return calc_score(inst, t, i), time.time() - s
        algos['NN -> Dist P/W -> BitFlip'] = run_bitflip

        def run_sa(inst):
            s = time.time()
            t = ttp_algorithms.tour_nearest_neighbor(inst)
            i = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            t, i = ttp_algorithms.solve_sa(inst, t, list(i), iterations=2000, algo_type=mode, Kw=KW_KCTSP, verbose=False)
            return calc_score(inst, t, i), time.time() - s
        algos['NN -> Dist P/W -> SA'] = run_sa

        # Pure SA (1 second time budget)
        def run_pure_sa_1s(inst):
            s = time.time()
            t, items = ttp_algorithms.solve_random(inst)
            t, items = ttp_algorithms.solve_sa(inst, t, list(items), max_time_sec=1.0, algo_type=mode, Kw=KW_KCTSP, verbose=False)
            return calc_score(inst, t, items), time.time() - s
        algos['SA (1s)'] = run_pure_sa_1s

        # # Pure SA for xlarge only (simple baseline with iterations)
        # if scenario_id == '5.1_xlarge':
        #     def run_pure_sa(inst):
        #         s = time.time()
        #         t, items = ttp_algorithms.solve_random(inst)
        #         t, items = ttp_algorithms.solve_sa(inst, t, list(items), iterations=1000, algo_type=mode, Kw=KW_KCTSP, verbose=False)
        #         return calc_score(inst, t, items), time.time() - s
        #     algos['SA (1000 iter)'] = run_pure_sa

        def run_all(inst):
            s = time.time()
            t = ttp_algorithms.tour_2opt(inst, ttp_algorithms.tour_nearest_neighbor(inst), max_time_sec=TIME_CUTOFF*0.2)
            i = ttp_algorithms.items_dist_profit_weight_ratio(inst, t)
            i = ttp_algorithms.items_bitflip(inst, t, list(i), algo_type=mode, Kw=KW_KCTSP, max_time_sec=TIME_CUTOFF*0.3)
            t, i = ttp_algorithms.solve_sa(inst, t, list(i), iterations=2000, algo_type=mode, Kw=KW_KCTSP, verbose=False)
            return calc_score(inst, t, i), time.time() - s
        algos['ALL Combined'] = run_all

        # PLNE only for small/medium instances
        if mode == 'kctsp' and scenario_id in ['5.1_small', '5.1_medium']:
            def run_plne(inst):
                if inst.dimension > 20: return None, 0
                s = time.time()
                try:
                    t, i = ttp_algorithms.solve_kctsp_pulp(inst, Kw=KW_KCTSP, time_limit=TIME_CUTOFF, solver='GUROBI', verbose=False)
                    if t: return inst.evaluate_kctsp(t, i, Kw=KW_KCTSP), time.time() - s
                except: pass
                return None, 0
            algos['PLNE (Gurobi)'] = run_plne

    return algos

# --- EXECUTION ---

def run_experiment(scenario_id):
    # Get hardcoded sizes for this scenario
    sizes = SCENARIO_SIZES.get(scenario_id)
    if sizes is None:
        print(f"{Fore.RED}Error: No sizes defined for scenario {scenario_id}{Style.RESET_ALL}")
        return
    
    meta = SCENARIO_META.get(scenario_id, {})
    title = meta.get('title', scenario_id)
    
    print(f"\n{Fore.CYAN}{'='*80}")
    print(f"SCENARIO {scenario_id}: {title}")
    print(f"{'='*80}{Style.RESET_ALL}")

    modes = ['distance'] if scenario_id.startswith('1') else (['kctsp'] if scenario_id.startswith('3') else ['kctsp', 'ttp'])
    if scenario_id.startswith('5.1'): modes = ['kctsp', 'ttp']

    for mode in modes:
        real_mode = 'ttp' if mode == 'distance' else mode
        print(f"\n{Fore.YELLOW}>>> Mode: {mode.upper()}{Style.RESET_ALL}")
        
        algos = get_scenario_algorithms(scenario_id, mode=real_mode)
        if not algos: continue

        results = {
            "scenario": scenario_id,
            "mode": mode,
            "sizes": [],
            "stats": {name: {"mean_obj": [], "obj_25": [], "obj_75": [], "mean_time": [], "time_25": [], "time_75": [], "timeout_at": []} for name in algos}
        }
        
        # Track which algorithms should be skipped for remaining sizes
        skipped_algos = set()

        for n_cities in sizes:
            n_items = n_cities * FIXED_ITEMS_RATIO
            print(f"\n{Fore.CYAN}Size: {n_cities} cities, {n_items} items{Style.RESET_ALL}")
            results["sizes"].append(n_cities)

            # Generate all instances first
            instance_files = []
            for i in range(ITERATIONS_PER_CONFIG):
                fpath = get_instance_file(n_cities, n_items, i)
                instance_files.append(fpath)

            batch_obj = {name: [] for name in algos}
            batch_time = {name: [] for name in algos}

            # Run each algorithm on all instances
            for name, func in algos.items():
                # Check if this algorithm should be skipped
                if name in skipped_algos:
                    results["stats"][name]["mean_obj"].append(None)
                    results["stats"][name]["obj_25"].append(None)
                    results["stats"][name]["obj_75"].append(None)
                    results["stats"][name]["mean_time"].append(None)
                    results["stats"][name]["time_25"].append(None)
                    results["stats"][name]["time_75"].append(None)
                    results["stats"][name]["timeout_at"].append(False)
                    print(f"\r  {Fore.WHITE}{name:35s}{Style.RESET_ALL} {Fore.YELLOW}[SKIPPED - took too long on smaller instance]{Style.RESET_ALL}")
                    continue
                    
                for i, fpath in enumerate(instance_files):
                    print(f"\r  {Fore.WHITE}{name:35s}{Style.RESET_ALL} [{i+1}/{ITERATIONS_PER_CONFIG}]...", end="", flush=True)
                    
                    inst = TTPInstance(fpath)
                    obj, t = func(inst)
                    
                    # Always track time, but only track objective if valid
                    if t > 0:  # Valid execution time
                        batch_time[name].append(t)
                    if obj is not None and obj != -float('inf'):
                        batch_obj[name].append(obj)
            
                # Calculate stats and print final result
                objs = batch_obj[name]
                times = batch_time[name]
                
                m_obj = np.mean(objs) if objs else None
                m_time = np.mean(times) if times else None
                obj_25 = float(np.percentile(objs, 25)) if objs else None
                obj_75 = float(np.percentile(objs, 75)) if objs else None
                time_25 = float(np.percentile(times, 25)) if times else None
                time_75 = float(np.percentile(times, 75)) if times else None
                
                # Check if algorithm took too long (timeout) OR failed to find solution
                timed_out = False
                if m_time is not None and m_time > TIME_CUTOFF * TIMEOUT_THRESHOLD:
                    timed_out = True
                    skipped_algos.add(name)
                
                # Also skip if no solution was found (PLNE timeout, infeasible, etc.)
                no_solution = m_obj is None and m_time is not None
                if no_solution:
                    skipped_algos.add(name)
                
                results["stats"][name]["mean_obj"].append(m_obj)
                results["stats"][name]["obj_25"].append(obj_25)
                results["stats"][name]["obj_75"].append(obj_75)
                results["stats"][name]["mean_time"].append(m_time)
                results["stats"][name]["time_25"].append(time_25)
                results["stats"][name]["time_75"].append(time_75)
                results["stats"][name]["timeout_at"].append(timed_out or no_solution)
                
                if m_obj is not None:
                    timeout_marker = f" {Fore.RED}[TIMEOUT - skipping larger]{Style.RESET_ALL}" if timed_out else ""
                    print(f"\r  {Fore.WHITE}{name:35s}{Style.RESET_ALL} {Fore.GREEN}[OK]{Style.RESET_ALL} Avg: {m_obj:10.2f} | Time: {m_time:6.3f}s{timeout_marker}")
                else:
                    # No valid solution found, but show time if available
                    if m_time is not None:
                        skip_marker = f" {Fore.RED}[NO SOLUTION - skipping larger]{Style.RESET_ALL}"
                        print(f"\r  {Fore.WHITE}{name:35s}{Style.RESET_ALL} {Fore.RED}[NO SOLUTION]{Style.RESET_ALL} Time: {m_time:6.3f}s{skip_marker}")
                    else:
                        print(f"\r  {Fore.WHITE}{name:35s}{Style.RESET_ALL} {Fore.RED}[SKIPPED]{Style.RESET_ALL}")

        fout = os.path.join(DIRS["results"], f"scen_{scenario_id}_{mode}.json")
        with open(fout, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"\n{Fore.GREEN}Saved: {fout}{Style.RESET_ALL}")

# --- PLOTTING ---

def get_styling(algo_name, scenario_id):
    """ Returns (color, linestyle, marker) - hardcoded for each scenario """
    
    # Scenario 1.1: Random vs Nearest Neighbor
    if scenario_id == '1.1':
        styles = {
            'Random': ('#1f77b4', '-', 'o'),  # Blue, solid, circle
            'Nearest Neighbor': ('#ff7f0e', '--', 's'),  # Orange, dashed, square
            'Strip': ('#9467bd', '-', 'D'),  # Purple, solid, diamond
            'Z-Order': ('#8c564b', '--', 'p'),  # Brown, dashed, pentagon
            'Farthest Insertion': ('#d62728', ':', '*'),  # Red, dotted, star
            'Held-Karp': ('#2ca02c', '-.', '^'),  # Green, dash-dot, triangle up
            'Brute Force': ('#7f7f7f', '-', 'x'),  # Gray, solid, x
        }
    
    # Scenario 1.2: Impact of 2-Opt
    elif scenario_id == '1.2':
        styles = {
            'Random':                    ('#1f77b4', '-', 'o'),   # Deep Blue
            'Random -> 2-Opt':           ('#aec7e8', '--', '^'),  # Light Blue

            'Nearest Neighbor':          ('#ff7f0e', '-', 's'),   # Deep Orange
            'Nearest Neighbor -> 2-Opt': ('#ffbb78', '--', 'v'),  # Light Orange

            'Strip':                     ('#2ca02c', '-', 'D'),   # Deep Green
            'Strip -> 2-Opt':            ('#98df8a', '--', 'h'),  # Light Green

            'Z-Order':                   ('#9467bd', '-', 'p'),   # Deep Purple
            'Z-Order -> 2-Opt':          ('#c5b0d5', '--', '*'),  # Light Purple

            'Farthest Insertion':          ('#d62728', '-', 'x'),   # Deep Red
            'Farthest Insertion -> 2-Opt': ('#ff9896', '--', '+'),  # Light Red
        }
    
    # Scenario 2.1: Packing Strategy Impact
    elif scenario_id == '2.1':
        styles = {
            'Random -> P/W': ('#1f77b4', ':', 'o'),  # Blue, dotted, circle
            'Random -> Dist P/W': ('#9467bd', '-', 'o'),  # Purple, solid, circle
            'NN -> P/W': ('#ff7f0e', ':', 's'),  # Orange, dotted, square
            'NN -> Dist P/W': ('#8c564b', '-', 's'),  # Brown, solid, square
            'NN -> 2Opt -> P/W': ('#2ca02c', ':', '^'),  # Green, dotted, triangle up
            'NN -> 2Opt -> Dist P/W': ('#d62728', '-', '^'),  # Red, solid, triangle up
            'Strip -> P/W': ('#17becf', ':', 'D'),  # Cyan, dotted, diamond
            'Strip -> Dist P/W': ('#ffbb78', '-', 'D'),  # Light orange, solid, diamond
            'Z-Order -> P/W': ('#98df8a', ':', 'p'),  # Light green, dotted, pentagon
            'Z-Order -> Dist P/W': ('#ff9896', '-', 'p'),  # Light red, solid, pentagon
        }
    
    # Scenario 2.2: BitFlip Impact
    elif scenario_id == '2.2':
        styles = {
            'NN -> No Items': ('#7f7f7f', '-', 'o'),  # Gray, solid, circle
            'NN -> P/W': ('#1f77b4', '-', 's'),  # Blue, solid, square
            'NN -> Dist P/W': ('#ff7f0e', '-', '^'),  # Orange, solid, triangle up
            'NN -> No Items -> BitFlip': ('#d62728', '--', 'D'),  # Red, dashed, diamond
            'NN -> P/W -> BitFlip': ('#2ca02c', '--', 'v'),  # Green, dashed, triangle down
            'NN -> Dist P/W -> BitFlip': ('#9467bd', '--', 'P'),  # Purple, dashed, plus
            'FF -> P/W -> BitFlip': ('#e377c2', '--', 'x'),  # Pink, dashed, x
            'FF -> Dist P/W -> BitFlip': ('#8c564b', '--', '+'),  # Brown, dashed, plus
            'Strip -> Dist P/W -> BitFlip': ('#17becf', '--', 'h'),  # Cyan, dashed, hexagon
            'Z-Order -> Dist P/W -> BitFlip': ('#ffbb78', '--', '*'),  # Light orange, dashed, star
        }
    
    # Scenario 3.1: PLNE Solvers
    elif scenario_id == '3.1':
        styles = {
            'PLNE (CBC)': ('#1f77b4', '-', 'D'),  # Blue, solid, diamond
            'PLNE (Gurobi)': ('#d62728', '-', 'o'),  # Red, solid, circle
            'PLNE Literature (CBC)': ('#2ca02c', '--', 's'),  # Green, dashed, square
            'PLNE Literature (Gurobi)': ('#ff7f0e', '--', '^'),  # Orange, dashed, triangle
        }
    
    # Scenario 4.1: SA Initialization
    elif scenario_id == '4.1':
        styles = {
            'Simulated Annealing (Pure)': ('#7f7f7f', '-', 'x'),  # Gray, solid, x
            'NN -> Dist P/W -> SA': ('#1f77b4', '-', 'o'),  # Blue, solid, circle
            'NN -> 2Opt -> Dist P/W -> SA': ('#ff7f0e', '--', 's'),  # Orange, dashed, square
            'NN -> Dist P/W -> BitFlip -> SA': ('#2ca02c', '-.', '^'),  # Green, dash-dot, triangle up
            'NN -> 2Opt -> Dist P/W -> BitFlip -> SA': ('#d62728', ':', 'v'),  # Red, dotted, triangle down
        }
    
    # Scenario 5.1: Global Comparison (all variants)
    elif scenario_id.startswith('5.1'):
        styles = {
            'Random': ('#7f7f7f', ':', 'x'),  # Gray, dotted, x
            'Brute Force': ('#d62728', '-', 'D'),  # Red, solid, diamond (large)
            'Held-Karp -> Dist P/W': ('#8c564b', '--', 'p'),  # Brown, dashed, pentagon
            'NN -> Dist P/W': ('#1f77b4', '-', 'o'),  # Blue, solid, circle
            'Strip -> Dist P/W': ('#17becf', '-', 's'),  # Cyan, solid, square
            'Z-Order -> Dist P/W': ('#ffbb78', '--', '^'),  # Light orange, dashed, triangle up
            'NN -> 2Opt -> Dist P/W': ('#ff7f0e', '--', 's'),  # Orange, dashed, square
            'NN -> Dist P/W -> BitFlip': ('#2ca02c', '-.', '^'),  # Green, dash-dot, triangle up
            'NN -> Dist P/W -> SA': ('#9467bd', ':', 'v'),  # Purple, dotted, triangle down
            'SA (1s)': ('#e377c2', '--', 'p'),  # Pink, dashed, pentagon
            # 'SA (1000 iter)': ('#8c564b', '--', '*'),  # Brown, dashed, star
            'ALL Combined': ('#000000', '-', 'P'),  # Black, solid, plus (filled)
            'PLNE (Gurobi)': ('#bcbd22', '-', 'h'),  # Yellow-green, solid, hexagon
        }
    
    else:
        # Default fallback
        styles = {}
    
    # Return style or default
    return styles.get(algo_name, ('#95a5a6', '-', 'o'))  # Gray default

def plot_results():
    files = sorted(glob.glob(os.path.join(DIRS["results"], "*.json")))
    if not files: return

    for js in files:
        with open(js, 'r') as f: data = json.load(f)
        
        sid = data['scenario']
        mode = data['mode']
        sizes = data['sizes']
        stats = data['stats']
        meta = SCENARIO_META.get(sid, {})

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        
        # Super Title
        plt.suptitle(f"{meta.get('title', sid)} [{mode.upper()}]\n{meta.get('subtitle', '')}", fontsize=16, fontweight='bold')

        # 1. Performance Plot
        percentile_drawn = False
        for algo, d in stats.items():
            color, ls, marker = get_styling(algo, sid)
            
            # Filter None
            x_clean = [sizes[i] for i, v in enumerate(d['mean_obj']) if v is not None]
            y_clean = [v for v in d['mean_obj'] if v is not None]
            y25_clean = [d['obj_25'][i] for i, v in enumerate(d['mean_obj']) if v is not None]
            y75_clean = [d['obj_75'][i] for i, v in enumerate(d['mean_obj']) if v is not None]
            
            if x_clean:
                ax1.plot(x_clean, y_clean, label=algo, color=color, linestyle=ls, marker=marker, linewidth=2, markersize=6, alpha=0.8)
                ax1.fill_between(x_clean, y25_clean, y75_clean, color=color, alpha=0.05)
                percentile_drawn = True

        # Axis Config 1
        ax1.set_xlabel("Number of Cities")
        ax1.set_ylabel("Total Distance" if mode == 'distance' else "Objective Score")
        if mode == 'distance':
            ax1.set_yscale('log')
            ax1.yaxis.set_major_formatter(ScalarFormatter())
            ax1.set_xscale('log')
            ax1.xaxis.set_major_formatter(ScalarFormatter())
        ax1.grid(True, which='both', linestyle='--', alpha=0.5)
        
        # Add percentile explanation to legend
        handles, labels = ax1.get_legend_handles_labels()
        if percentile_drawn:
            from matplotlib.patches import Patch
            handles.append(Patch(facecolor='gray', alpha=0.2, label='25th-75th Percentile'))
        ax1.legend(handles=handles, fontsize=9)
        
        # Set ylim for 5.1 to ignore low-performing algorithms
        if sid.startswith('5.1'):
            all_y = []
            for algo, d in stats.items():
                if algo not in ['Random', 'SA (1s)', 'SA (1000 iter)']:
                    y_clean = [v for v in d['mean_obj'] if v is not None]
                    all_y.extend(y_clean)
            if all_y:
                y_min = min(all_y)
                y_max = max(all_y)
                if y_max > y_min:
                    margin = 0.05 * (y_max - y_min)
                    ax1.set_ylim(y_min - margin, y_max + margin)
                else:
                    ax1.set_ylim(y_min * 0.95, y_max * 1.05)
        
        # 2. Time Plot
        for algo, d in stats.items():
            color, ls, marker = get_styling(algo, sid)
            
            # Filter None and handle 0 values for log scale
            x_clean = []
            y_clean = []
            y25_clean = []
            y75_clean = []
            for i, v in enumerate(d['mean_time']):
                if v is not None:
                    x_clean.append(sizes[i])
                    # Replace 0 with small value (0.0001) for log scale plotting
                    y_clean.append(max(v, 0.0000001))
                    y25_clean.append(max(d['time_25'][i] if d['time_25'][i] is not None else 0.0001, 0.0001))
                    y75_clean.append(max(d['time_75'][i] if d['time_75'][i] is not None else 0.0001, 0.0001))
            
            # Find timeout points (red x markers)
            timeout_at = d.get('timeout_at', [])
            x_timeout = []
            y_timeout = []
            for i, (v, t) in enumerate(zip(d['mean_time'], timeout_at)):
                if v is not None and t:
                    x_timeout.append(sizes[i])
                    y_timeout.append(max(v, 0.0001))
            
            if x_clean:
                ax2.plot(x_clean, y_clean, label=algo, color=color, linestyle=ls, marker=marker, linewidth=2, markersize=6, alpha=0.8)
                ax2.fill_between(x_clean, y25_clean, y75_clean, color=color, alpha=0.15)
                # Plot red X at timeout points
                if x_timeout:
                    ax2.scatter(x_timeout, y_timeout, color='red', marker='x', s=150, linewidths=3, zorder=10)

        # Add time limit line (except for scenario 4.1 which uses fixed time budget)
        if sid != '4.1':
            ax2.axhline(y=TIME_CUTOFF, color='red', linestyle=':', linewidth=2, label=f'Time Limit ({TIME_CUTOFF}s)', zorder=5)

        # Axis Config 2
        ax2.set_xlabel("Number of Cities")
        ax2.set_ylabel("Execution Time (s)")
        
        # Use linear scale for scenario 4.1, log scale for others
        if sid == '4.1':
            ax2.set_yscale('linear')
        else:
            ax2.set_yscale('log')
            # Configure y-axis to show only powers of 10
            from matplotlib.ticker import LogLocator
            ax2.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
            ax2.yaxis.set_minor_locator(LogLocator(base=10.0, subs='auto', numticks=15))
            ax2.yaxis.set_major_formatter(ScalarFormatter())
            ax2.yaxis.set_minor_formatter(plt.NullFormatter())  # Hide minor tick labels
        
        ax2.grid(True, which='both', linestyle='--', alpha=0.5)
        ax2.legend(fontsize=9)

        # TOP X-AXIS (Items) for non-Distance plots
        if mode != 'distance':
            # Create a secondary x-axis for Items
            def num_items(x): return x * FIXED_ITEMS_RATIO
            def num_cities(x): return x / FIXED_ITEMS_RATIO
            
            secax1 = ax1.secondary_xaxis('top', functions=(num_items, num_cities))
            secax1.set_xlabel(f'Number of Items (Ratio {FIXED_ITEMS_RATIO})')
            
            secax2 = ax2.secondary_xaxis('top', functions=(num_items, num_cities))
            secax2.set_xlabel(f'Number of Items (Ratio {FIXED_ITEMS_RATIO})')

        plt.tight_layout(rect=[0, 0.03, 1, 0.92]) # Make room for suptitle
        outpath = os.path.join(DIRS["plots"], f"plot_{sid}_{mode}.png")
        plt.savefig(outpath, dpi=150)
        plt.close()
        print(f"Generated {outpath}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'plot', 'all'])
    parser.add_argument('--scenario', help="Run specific scenario (e.g. 2.1)")
    args = parser.parse_args()

    ensure_directories()
    
    # Scenario definitions - now includes multiple 5.1 variants
    to_run = ['1.1', '1.2', '2.1', '2.2', '3.1', '4.1', '5.1_small', '5.1_medium', '5.1_large', '5.1_xlarge']
    if args.scenario: to_run = [args.scenario]

    if args.action in ['run', 'all']:
        for sid in to_run:
            run_experiment(sid)

    if args.action in ['plot', 'all']:
        plot_results()

if __name__ == "__main__":
    main()