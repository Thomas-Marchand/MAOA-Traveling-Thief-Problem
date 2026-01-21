import time
from ttp_instance import TTPInstance
import ttp_algorithms as algos

# FILE = "data/a5_n4.ttp"
# FILE = "data/a280_n1395_uncorr-similar-weights_05.ttp"
# FILE = "data/fnl4461_n44600_uncorr_10.ttp"
# FILE = "data/pla33810_n169045_uncorr-similar-weights_05.ttp"
FILE = "data/pla33810_n338090_uncorr_10.ttp"
Kw = 0.01
twoopt_time_lim = 300.0

instance = TTPInstance(FILE)

print(f"Instance: {instance.name} | Dimensions: {instance.dimension} cities, {len(instance.items)} items")
print("-" * 100)

results = []

# --- Algorithms ---
# Random
print("Random Tour + Random Packing")
t0 = time.time()
tour_rnd, items_rnd = algos.solve_random(instance)
dt_rnd = time.time() - t0

kctsp_rnd = instance.evaluate_kctsp(tour_rnd, items_rnd, Kw)
ttp_rnd = instance.evaluate_ttp(tour_rnd, items_rnd)
results.append(("Random + Random", dt_rnd, dt_rnd, kctsp_rnd, ttp_rnd))

# Strips Tour + Dist/Profit/Weight Ratio Packing
print("Strips Tour + Dist/P/W Ratio Packing")
t0 = time.time()
tour_strip = algos.tour_strip(instance)
items_strip = algos.items_dist_profit_weight_ratio(instance, tour_strip)
dt_strip = time.time() - t0

kctsp_strip = instance.evaluate_kctsp(tour_strip, items_strip, Kw)
ttp_strip = instance.evaluate_ttp(tour_strip, items_strip)
results.append(("Strips + Dist/P/W", dt_strip, dt_strip, kctsp_strip, ttp_strip))

# Z Order Tour + Dist/Profit/Weight Ratio Packing
print("Z Order Tour + Dist/P/W Ratio Packing")
t0 = time.time()
tour_z_order = algos.tour_z_order(instance)
items_z_order = algos.items_dist_profit_weight_ratio(instance, tour_z_order)
dt_z_order = time.time() - t0

kctsp_z_order = instance.evaluate_kctsp(tour_z_order, items_z_order, Kw)
ttp_z_order = instance.evaluate_ttp(tour_z_order, items_z_order)
results.append(("Z Order + Dist/P/W", dt_z_order, dt_z_order, kctsp_z_order, ttp_z_order))

# NN + Dist/Profit/Weight Ratio (only if less than 5000 cities)
# if instance.dimension <= 5000:
if True:
    print("Nearest Neighbor + Dist/P/W Ratio Packing")
    t0 = time.time()
    tour_nn = algos.tour_nearest_neighbor(instance, verbose=True)
    items_nn = algos.items_dist_profit_weight_ratio(instance, tour_nn)
    dt_nn = time.time() - t0

    kctsp_nn = instance.evaluate_kctsp(tour_nn, items_nn, Kw)
    ttp_nn = instance.evaluate_ttp(tour_nn, items_nn)
    results.append(("NN + Dist/P/W", dt_nn, dt_nn, kctsp_nn, ttp_nn))

    # 2-Opt after NN + Dist/Profit/Weight Ratio
    print("NN & Dist/P/W -> 2-Opt")
    t0 = time.time()
    tour_nn_2opt = algos.tour_2opt(instance, tour_nn, max_time_sec=twoopt_time_lim, verbose=True)
    items_nn_2opt = algos.items_dist_profit_weight_ratio(instance, tour_nn_2opt)
    dt_nn_2opt = time.time() - t0   

    kctsp_nn_2opt = instance.evaluate_kctsp(tour_nn_2opt, items_nn_2opt, Kw)
    ttp_nn_2opt = instance.evaluate_ttp(tour_nn_2opt, items_nn_2opt)
    results.append(("NN -> 2-Opt + Dist/P/W", dt_nn_2opt, dt_nn_2opt, kctsp_nn_2opt, ttp_nn_2opt))

    # BitFlip after
    print("NN & Dist/P/W -> 2-Opt + BitFlip")
    t0 = time.time()
    items_nn_2opt_bf_kctsp = algos.items_bitflip(instance, tour_nn_2opt, items_nn_2opt, algo_type='kctsp', Kw=Kw, verbose=True)
    dt_kctsp_nn_2opt_bf = time.time() - t0
    kctsp_nn_2opt_bf = instance.evaluate_kctsp(tour_nn_2opt, items_nn_2opt_bf_kctsp, Kw)

    t0 = time.time()
    items_nn_2opt_bf_ttp = algos.items_bitflip(instance, tour_nn_2opt, items_nn_2opt, algo_type='ttp', verbose=True)
    dt_ttp_nn_2opt_bf = time.time() - t0
    ttp_nn_2opt_bf = instance.evaluate_ttp(tour_nn_2opt, items_nn_2opt_bf_ttp)

    results.append(("NN -> 2-Opt + BitFlip", dt_kctsp_nn_2opt_bf, dt_ttp_nn_2opt_bf, kctsp_nn_2opt_bf, ttp_nn_2opt_bf))

    # Farthest First + Dist/Profit/Weight Ratio
    print("Farthest First + Dist/P/W Ratio Packing")
    t0 = time.time()
    tour_ff = algos.tour_farthest_insertion(instance, verbose=True)
    items_ff = algos.items_dist_profit_weight_ratio(instance, tour_ff)
    dt_ff = time.time() - t0

    kctsp_ff = instance.evaluate_kctsp(tour_ff, items_ff, Kw)
    ttp_ff = instance.evaluate_ttp(tour_ff, items_ff)
    results.append(("Farthest First + Dist/P/W", dt_ff, dt_ff, kctsp_ff, ttp_ff))

    # 2opt after Farthest First + Dist/Profit/Weight Ratio
    print("FF & Dist/P/W -> 2-Opt")
    t0 = time.time()
    tour_ff_2opt = algos.tour_2opt(instance, tour_ff, max_time_sec=twoopt_time_lim, verbose=True)
    items_ff_2opt = algos.items_dist_profit_weight_ratio(instance, tour_ff_2opt)
    dt_ff_2opt = time.time() - t0

    kctsp_ff_2opt = instance.evaluate_kctsp(tour_ff_2opt, items_ff_2opt, Kw)
    ttp_ff_2opt = instance.evaluate_ttp(tour_ff_2opt, items_ff_2opt)
    results.append(("FF -> 2-Opt + Dist/P/W", dt_ff_2opt, dt_ff_2opt, kctsp_ff_2opt, ttp_ff_2opt))

    # BitFlip after
    print("FF & Dist/P/W -> 2-Opt + BitFlip")
    t0 = time.time()
    items_ff_2opt_bf_kctsp = algos.items_bitflip(instance, tour_ff_2opt, items_ff_2opt, algo_type='kctsp', Kw=Kw, verbose=True)
    dt_kctsp_ff_2opt_bf = time.time() - t0
    kctsp_ff_2opt_bf = instance.evaluate_kctsp(tour_ff_2opt, items_ff_2opt_bf_kctsp, Kw)

    t0 = time.time()
    items_ff_2opt_bf_ttp = algos.items_bitflip(instance, tour_ff_2opt, items_ff_2opt, algo_type='ttp', verbose=True)
    dt_ttp_ff_2opt_bf = time.time() - t0
    ttp_ff_2opt_bf = instance.evaluate_ttp(tour_ff_2opt, items_ff_2opt_bf_ttp)

    results.append(("FF -> 2-Opt + BitFlip", dt_kctsp_ff_2opt_bf, dt_ttp_ff_2opt_bf, kctsp_ff_2opt_bf, ttp_ff_2opt_bf))

    # print(tour_ff_2opt, items_ff_2opt_bf_ttp, len(tour_ff_2opt))
    instance.save_solution(f"solutions/{instance.name}_solution_ff_2opt_bf.ttp.sol", tour_ff_2opt, items_ff_2opt_bf_ttp)

    # SA after
    print("FF & Dist/P/W -> 2-Opt + BitFlip -> SA")
    t0 = time.time()
    tour_ff_2opt_bf_sa_kctsp, items_ff_2opt_bf_sa_kctsp = algos.solve_sa(instance, tour_ff_2opt, items_ff_2opt_bf_kctsp, T_start=100.0, T_end=0.1, algo_type='kctsp', Kw=Kw, max_time_sec=300)
    dt_ff_2opt_bf_sa = time.time() - t0
    kctsp_ff_2opt_bf_sa = instance.evaluate_kctsp(tour_ff_2opt_bf_sa_kctsp, items_ff_2opt_bf_sa_kctsp, Kw)
    t0 = time.time()
    tour_ff_2opt_bf_sa_ttp, items_ff_2opt_bf_sa_ttp = algos.solve_sa(instance, tour_ff_2opt, items_ff_2opt_bf_ttp, T_start=100.0, T_end=0.01, algo_type='ttp', max_time_sec=300)
    dt_ff_2opt_bf_sa_2 = time.time() - t0
    ttp_ff_2opt_bf_sa = instance.evaluate_ttp(tour_ff_2opt_bf_sa_ttp, items_ff_2opt_bf_sa_ttp)
    results.append(("FF -> 2-Opt + BitFlip -> SA", dt_ff_2opt_bf_sa, dt_ff_2opt_bf_sa_2, kctsp_ff_2opt_bf_sa, ttp_ff_2opt_bf_sa))



# --- Table ---
print("\n" + "="*135)
print(f"{'ALGORITHM':<30} | {'TIME KCTSP (s)':>14} | {'TIME TTP (s)':>14} | {'KCTSP SCORE':>20} | {'TTP SCORE':>20}")
print("="*135)

for name, dt_k, dt_t, k_score, t_score in results:
    print(f"{name:<30} | {dt_k:14.4f} | {dt_t:14.4f} | {k_score:20.4f} | {t_score:20.4f}")

print("="*135)

# plot
# instance.plot_solution(tour_rnd, items_rnd, title="Heuristic Method: Random Tour + Random Packing (TTP)", sub_nodes_count=None, base_height=48, full_detail=True, objective='ttp', verbose=True)
# instance.plot_solution(tour_strip, items_strip, title="Heuristic Method: Strip Tour + Dist/Profit/Weight Ratio Packing (TTP)", sub_nodes_count=None, base_height=96, full_detail=False, objective='ttp', show=False, verbose=True)
# instance.plot_solution(tour_z_order, items_z_order, title="Heuristic Method: Z-Order Tour + Dist/Profit/Weight Ratio Packing (TTP)", sub_nodes_count=None, base_height=48, full_detail=True, objective='ttp', verbose=True)