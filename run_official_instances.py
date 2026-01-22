import time
import os
import copy
import ttp_algorithms as algos
from ttp_instance import TTPInstance

# --- CONFIGURATION ---
INSTANCES = [
    "data/a280_n1395_uncorr-similar-weights_05.ttp",
    # "data/fnl4461_n44600_uncorr_10.ttp",
    # "data/pla33810_n338090_uncorr_10.ttp"
]

GLOBAL_TIME_LIMIT = 1.0 # Limit per instance per configuration (seconds)

# Kw parameter for KCTSP scoring
Kw_VAL = 0.00000001 # 1e-8

print(f"{'='*100}")
print(f"TTP ALGORITHM BENCHMARK SUITE")
print(f"Global Time Limit per Chain: {GLOBAL_TIME_LIMIT} seconds")
print(f"{'='*100}\n")

for file_path in INSTANCES:
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        continue # Skip to next instance

    instance = TTPInstance(file_path)
    print(f"Processing: {instance.name}")
    print(f"Dimensions: {instance.dimension} cities, {len(instance.items)} items")
    print(f"{'-'*100}")

    results = []

    # --- HELPER FUNCTIONS ---
    def record_result(algo_name, time_k, time_t, tour, items): # calculates scores
        k_score = instance.evaluate_kctsp(tour, items, Kw_VAL)
        t_score = instance.evaluate_ttp(tour, items)
        results.append({"name": algo_name, "time_k": time_k, "time_t": time_t, "k_score": k_score, "t_score": t_score})
        print(f"  [DONE] {algo_name:<40} | Time: {max(time_k, time_t):6.4f}s | KCTSP: {k_score:10.4f}")

    def get_remaining_time(start_ref):
        return max(0.01, GLOBAL_TIME_LIMIT - (time.time() - start_ref))

    # ratios: list of floats [0.0 - 1.0].
    #   Example: 2Opt+BF+SA -> [0.2, 0.5, 1.0]
    #   1. 2Opt gets 0.2 * Remaining
    #   2. BF gets 0.5 * New Remaining (which equals 30% of original if 2opt used full budget, but adapts if 2opt finishes early)
    #   3. SA gets 1.0 * New Remaining
    def run_optimization_chain(base_name, base_tour, base_items, base_time, steps_algos, ratios, obj_mode):
        """
        steps_algos: list of names ['2opt', 'bitflip', 'sa']
        ratios: list of budgets relative to *current remaining time*
        obj_mode: 'kctsp' or 'ttp'
        """
        
        chain_name = f"{base_name} + {' + '.join([s.replace('bitflip','BitFlip').replace('sa','SA').replace('2opt','2-Opt') for s in steps_algos])}"
        if len(steps_algos) == 0: return

        print(f"  ...Running chain ({obj_mode.upper()}): {chain_name}")

        start_time_after_base_time = time.time() - base_time
        
        curr_tour = base_tour
        curr_items = list(base_items)
        
        total_elapsed = base_time

        for idx, algo in enumerate(steps_algos):
            remaining_time = GLOBAL_TIME_LIMIT - (time.time() - start_time_after_base_time)
            
            if remaining_time <= 0.1:
                print(f"    ! Timeout before {algo}")
                break

            ratio = ratios[idx]
            budget = remaining_time * ratio
            budget = max(budget, 0.1) # ensure minimum time for each algorithm

            step_start = time.time()
            
            if algo == '2opt':
                curr_tour = algos.tour_2opt(instance, curr_tour, max_time_sec=budget, verbose=True)
            
            elif algo == 'bitflip':
                curr_items = algos.items_bitflip(instance, curr_tour, curr_items, algo_type=obj_mode, Kw=Kw_VAL, max_time_sec=budget, verbose=True)

            elif algo == 'sa':
                curr_tour, curr_items = algos.solve_sa(instance, curr_tour, curr_items, algo_type=obj_mode, Kw=Kw_VAL, max_time_sec=budget, verbose=True, T_start=100, T_end=0.1)

            step_duration = time.time() - step_start
            total_elapsed += step_duration
            print(f"    -> {algo} used {step_duration:.2f}s (Budget: {budget:.2f}s)")

        return chain_name, total_elapsed, curr_tour, curr_items
    
    # Configurations
    # Starting from Glouton + Dist P/W
    chain_configs = [
        # + BitFlip
        (['bitflip'], [1.0]),
        # + 2-Opt + BitFlip
        # (['2opt', 'bitflip'], [0.5, 1.0]),
        # + 2-Opt + BitFlip + SA
        (['2opt', 'bitflip', 'sa'], [0.2, 0.5, 1.0]) # 20% 2opt, 30% BF, 50% SA
    ]

    # === BASELINE & PRE-CALCULATIONS ===
    
    # --- Random ---
    t0 = time.time()
    tour_rnd = algos.tour_random(instance)
    t_rnd = time.time() - t0

    # + Random
    t0 = time.time()
    items_rnd = algos.items_random(instance)
    t_rnd_rnd = t_rnd + (time.time() - t0)
    record_result("Random & Random", t_rnd_rnd, t_rnd_rnd, tour_rnd, items_rnd)

    # + P/W (Reuse tour)
    t0 = time.time()
    items_rnd_pw = algos.items_profit_weight_ratio(instance, tour_rnd)
    t_rnd_pw = t_rnd + (time.time() - t0)
    record_result("Random & P/W", t_rnd_pw, t_rnd_pw, tour_rnd, items_rnd_pw)

    # + Dist P/W (Reuse tour)
    t0 = time.time()
    items_rnd_dpw = algos.items_dist_profit_weight_ratio(instance, tour_rnd)
    t_rnd_dpw = t_rnd + (time.time() - t0)
    record_result("Random & Dist P/W", t_rnd_dpw, t_rnd_dpw, tour_rnd, items_rnd_dpw)

    # --- Strip ---
    t0 = time.time()
    tour_strip = algos.tour_strip(instance)
    t_strip_gen = time.time() - t0
    
    # + Random (Reuse tour and items)
    t_strip_rnd = t_strip_gen + t_rnd_rnd
    record_result("Strip & Random", t_strip_rnd, t_strip_rnd, tour_strip, items_rnd)

    # + Dist P/W (Reuse tour)
    t0 = time.time()
    items_strip_dpw = algos.items_dist_profit_weight_ratio(instance, tour_strip)
    t_strip_dpw = t_strip_gen + (time.time() - t0)
    record_result("Strip & Dist P/W", t_strip_dpw, t_strip_dpw, tour_strip, items_strip_dpw)

    # === NEAREST NEIGHBOR (NN) ===
    print("\n  [Running NN Base...]")
    t0 = time.time()
    tour_nn = algos.tour_nearest_neighbor(instance, verbose=True)
    t_nn_base = time.time() - t0

    # + Random (Reuse tour and items)
    t_nn_rnd = t_nn_base + t_rnd_rnd
    record_result("NN & Random", t_nn_rnd, t_nn_rnd, tour_nn, items_rnd)

    # + Dist P/W (Reuse tour) (Foundation for all NN optimizations)
    t0 = time.time()
    items_nn_dpw = algos.items_dist_profit_weight_ratio(instance, tour_nn)
    t_nn_dpw = t_nn_base + (time.time() - t0)
    record_result("NN & Dist P/W", t_nn_dpw, t_nn_dpw, tour_nn, items_nn_dpw)

    # + 2-Opt (Reuse NN tour and items)
    t0 = time.time()
    # tour_nn_2opt = algos.tour_2opt(instance, tour_nn, max_time_sec=get_remaining_time(t0), verbose=True)
    tour_nn_2opt = algos.tour_2opt(instance, tour_nn, max_time_sec=GLOBAL_TIME_LIMIT - t_nn_dpw, verbose=True)
    t_nn_2opt = t_nn_dpw + (time.time() - t0)
    record_result("NN & Dist P/W + 2-Opt", t_nn_2opt, t_nn_2opt, tour_nn_2opt, items_nn_dpw)

    # # + Dist P/W again
    # t0 = time.time()
    # items_nn_2opt_dpw = algos.items_dist_profit_weight_ratio(instance, tour_nn_2opt)
    # t_nn_2opt_dpw = t_nn_2opt + (time.time() - t0)
    # record_result("NN & Dist P/W + 2-Opt + Dist P/W", t_nn_2opt_dpw, t_nn_2opt_dpw, tour_nn_2opt, items_nn_2opt_dpw)

    for steps_algos, ratios in chain_configs:
        res_k = run_optimization_chain("NN & Dist P/W", tour_nn, items_nn_dpw, t_nn_dpw, steps_algos, ratios, 'kctsp')
        res_t = run_optimization_chain("NN & Dist P/W", tour_nn, items_nn_dpw, t_nn_dpw, steps_algos, ratios, 'ttp')

        name_k, time_k, tour_k, items_k = res_k
        name_t, time_t, tour_t, items_t = res_t
        
        if name_k != name_t: print("! WARNING: Name mismatch !")

        k_score_final = instance.evaluate_kctsp(tour_k, items_k, Kw_VAL)
        t_score_final = instance.evaluate_ttp(tour_t, items_t)

        results.append({"name": name_k, "time_k": time_k, "time_t": time_t, "k_score": k_score_final, "t_score": t_score_final})
        print(f"  [DONE] {name_k:<40} | Tk: {time_k:6.4f}s | Tt: {time_t:6.4f}s")

        # res_k_2 = run_optimization_chain("NN & Dist P/W & 2-Opt & Dist P/W", tour_nn_2opt, items_nn_2opt_dpw, t_nn_2opt_dpw, steps_algos, ratios, 'kctsp')
        # res_t_2 = run_optimization_chain("NN & Dist P/W & 2-Opt & Dist P/W", tour_nn_2opt, items_nn_2opt_dpw, t_nn_2opt_dpw, steps_algos, ratios, 'ttp')    

        # name_k_2, time_k_2, tour_k_2, items_k_2 = res_k_2
        # name_t_2, time_t_2, tour_t_2, items_t_2 = res_t_2

        # if name_k_2 != name_t_2: print("! WARNING: Name mismatch !")

        # k_score_final_2 = instance.evaluate_kctsp(tour_k_2, items_k_2, Kw_VAL)
        # t_score_final_2 = instance.evaluate_ttp(tour_t_2, items_t_2)

        # results.append({"name": name_k_2, "time_k": time_k_2, "time_t": time_t_2, "k_score": k_score_final_2, "t_score": t_score_final_2})
        # print(f"  [DONE] {name_k_2:<40} | Tk: {time_k_2:6.4f}s | Tt: {time_t_2:6.4f}s")


    # === FARTHEST FIRST (FF) ===
    print("\n  [Running FF Base...]")
    t0 = time.time()
    tour_ff = algos.tour_farthest_insertion(instance, verbose=True)
    t_ff_base = time.time() - t0

    # + Random (Reuse tour and items)
    t_ff_rnd = t_ff_base + t_rnd_rnd
    record_result("FF & Random", t_ff_rnd, t_ff_rnd, tour_ff, items_rnd)
    
    # + Dist P/W (Reuse tour) (Foundation for all FF optimizations)
    t0 = time.time()
    items_ff_dpw = algos.items_dist_profit_weight_ratio(instance, tour_ff)
    t_ff_dpw = t_ff_base + (time.time() - t0)
    record_result("FF & Dist P/W", t_ff_dpw, t_ff_dpw, tour_ff, items_ff_dpw)

    # + 2-Opt (Reuse FF tour and items)
    t0 = time.time()
    # tour_ff_2opt = algos.tour_2opt(instance, tour_ff, max_time_sec=get_remaining_time(t0), verbose=True)
    tour_ff_2opt = algos.tour_2opt(instance, tour_ff, max_time_sec=GLOBAL_TIME_LIMIT - t_ff_dpw, verbose=True)
    t_ff_2opt = t_ff_dpw + (time.time() - t0)
    record_result("FF & Dist P/W + 2-Opt", t_ff_2opt, t_ff_2opt, tour_ff_2opt, items_ff_dpw)

    # # + Dist P/W again
    # t0 = time.time()
    # items_ff_2opt_dpw = algos.items_dist_profit_weight_ratio(instance, tour_ff_2opt)
    # t_ff_2opt_dpw = t_ff_2opt + (time.time() - t0)
    # record_result("FF & Dist P/W + 2-Opt + Dist P/W", t_ff_2opt_dpw, t_ff_2opt_dpw, tour_ff_2opt, items_ff_2opt_dpw)

    # Reuse same chain configs as NN
    for steps_algos, ratios in chain_configs:
        # --- Branch KCTSP ---
        res_k = run_optimization_chain(
            "FF & Dist P/W", tour_ff, items_ff_dpw, t_ff_dpw, 
            steps_algos, ratios, 'kctsp'
        )
        # --- Branch TTP ---
        res_t = run_optimization_chain(
            "FF & Dist P/W", tour_ff, items_ff_dpw, t_ff_dpw, 
            steps_algos, ratios, 'ttp'
        )

        if res_k and res_t:
            name_k, time_k, tour_k, items_k = res_k
            name_t, time_t, tour_t, items_t = res_t
            
            k_score_final = instance.evaluate_kctsp(tour_k, items_k, Kw_VAL)
            t_score_final = instance.evaluate_ttp(tour_t, items_t)

            results.append({"name": name_k, "time_k": time_k, "time_t": time_t, "k_score": k_score_final, "t_score": t_score_final})
            print(f"  [DONE] {name_k:<40} | Tk: {time_k:6.4f}s | Tt: {time_t:6.4f}s")

    # FINAL TABLE
    print("\n" + "="*145)
    print(f"RESULTS FOR {instance.name} (Kw={Kw_VAL})")
    print(f"{'ALGORITHM':<65} | {'TIME KCTSP':>12} | {'TIME TTP':>12} | {'KCTSP SCORE':>25} | {'TTP SCORE':>25}")
    print("-" * 145)
    
    for r in results:
        print(f"{r['name']:<65} | {r['time_k']:12.4f} | {r['time_t']:12.4f} | {r['k_score']:25.2f} | {r['t_score']:25.2f}")
    
    print("="*145 + "\n\n")
