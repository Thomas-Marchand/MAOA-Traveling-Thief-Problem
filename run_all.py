import time
import os
import math
from ttp_instance import TTPInstance
import ttp_algorithms

files = [
    "data/a280_n279_bounded-strongly-corr_01.ttp",
    "data/a280_n1395_uncorr-similar-weights_05.ttp",
    "data/a280_n2790_uncorr_10.ttp",
    "data/fnl4461_n4460_bounded-strongly-corr_01.ttp",
    "data/fnl4461_n22300_uncorr-similar-weights_05.ttp",
    "data/fnl4461_n44600_uncorr_10.ttp",
    "data/pla33810_n33809_bounded-strongly-corr_01.ttp",
    "data/pla33810_n169045_uncorr-similar-weights_05.ttp",
    "data/pla33810_n338090_uncorr_10.ttp"
]

Kw = 1.0 # KCTSP weight factor
SA_TIME_BUDGET = 10.0 # seconds for SA
results = []

print(f"{'='*100}")
print(f"Starting TTP/KCTSP Benchmark on {len(files)} files")
print(f"Algorithms: Random, NN + Heuristic Packing, SA (1s)")
print(f"{'='*100}\n")

for file_path in files:

    print(f"\n---+++=== Processing: {os.path.basename(file_path)} ===+++---")
    
    # 1. Load Instance
    start_load = time.time()
    instance = TTPInstance(file_path)
    print(f"Loaded: {instance.name} (Dim: {instance.dimension}, Cap: {instance.capacity}) in {time.time()-start_load:.2f}s")

    row_data = {
        "name": instance.name,
        "dim": instance.dimension
    }

    # Random Tour + Greedy Packing
    print("-> Running Random + Greedy...")
    rand_tour, rand_items = ttp_algorithms.solve_random_tour(instance)
    
    row_data['rnd_kctsp'] = instance.evaluate_kctsp(rand_tour, rand_items, Kw)
    row_data['rnd_ttp'] = instance.evaluate_ttp(rand_tour, rand_items)
    print(f"   [Random] KCTSP: {row_data['rnd_kctsp']:.2f} | TTP: {row_data['rnd_ttp']:.2f}")


    # Nearest Neighbor + Dist/Profit/Weight Ratio
    print("-> Running NN + Dist/P/W Packing")
    # Generate Tour
    nn_start = time.time()
    nn_tour = ttp_algorithms.nearest_neighbor_tour(instance, verbose=True)
    print(f"   [NN Tour] Generated in {time.time() - nn_start:.2f}s")
    
    pack_start = time.time()
    final_tour_nn, nn_items = ttp_algorithms.solve_items_dist_profit_weight_ratio(instance, nn_tour)
    print(f"   [NN Pack] Items selected in {time.time() - pack_start:.2f}s")

    row_data['nn_kctsp'] = instance.evaluate_kctsp(final_tour_nn, nn_items, Kw)
    row_data['nn_ttp'] = instance.evaluate_ttp(final_tour_nn, nn_items)
    print(f"   [NN+Heur] KCTSP: {row_data['nn_kctsp']:.2f} | TTP: {row_data['nn_ttp']:.2f}")


    # Simulated Annealing (1s)

    print("-> Running SA (1s) targeting KCTSP...")
    sa_kctsp_tour, sa_kctsp_items = ttp_algorithms.solve_with_sa(
        instance, 
        initial_tour=rand_tour, 
        initial_items=rand_items,
        max_time_sec=SA_TIME_BUDGET,
        verbose=True, 
        algo_type='kctsp',
        Kw=Kw
    )
    row_data['sa_kctsp_val'] = instance.evaluate_kctsp(sa_kctsp_tour, sa_kctsp_items, Kw)

    print("-> Running SA (1s) targeting TTP...")
    sa_ttp_tour, sa_ttp_items = ttp_algorithms.solve_with_sa(
        instance,
        initial_tour=rand_tour, 
        initial_items=rand_items,
        max_time_sec=SA_TIME_BUDGET, 
        verbose=True, 
        algo_type='ttp'
    )
    row_data['sa_ttp_val'] = instance.evaluate_ttp(sa_ttp_tour, sa_ttp_items)
    
    print(f"   [SA Results] Best KCTSP Found: {row_data['sa_kctsp_val']:.2f} | Best TTP Found: {row_data['sa_ttp_val']:.2f}")
    print("-" * 50)
    
    results.append(row_data)

# Summary Table
print("\n\n")
print("=" * 208)
print(f"{'BENCHMARK RESULTS':^208}")
print("=" * 208)

# Name | Dim | Rnd KCTSP | NN KCTSP | SA KCTSP | Rnd TTP | NN TTP | SA TTP
header = f"| {'Instance':<40} | {'Dim':<8} | {'Rnd KCTSP':>25} | {'NN+Dist KCTSP':>25} | {'SA(10s) KCTSP':>25} || {'Rnd TTP':>25} | {'NN+Dist TTP':>25} | {'SA(10s) TTP':>25} |"
print("-" * 208)
print(header)
print("-" * 208)

for r in results:
    line = (
        f"| {r['name']:<40} | "
        f"{r['dim']:<8} | "
        f"{r['rnd_kctsp']:25.2f} | "
        f"{r['nn_kctsp']:25.2f} | "
        f"{r['sa_kctsp_val']:25.2f} || "
        f"{r['rnd_ttp']:25.2f} | "
        f"{r['nn_ttp']:25.2f} | "
        f"{r['sa_ttp_val']:25.2f} |"
    )
    print(line)

print("-" * 208)
print(f"Note: KCTSP evaluated with Kw={Kw}")