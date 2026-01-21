import time
from ttp_instance import TTPInstance
import ttp_algorithms as algos

# FILE = "data/a280_n1395_uncorr-similar-weights_05.ttp"
FILE = "data/fnl4461_n44600_uncorr_10.ttp"
# FILE = "data/pla33810_n169045_uncorr-similar-weights_05.ttp"
Kw = 1.0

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
results.append(("Random + Random", dt_rnd, kctsp_rnd, ttp_rnd))

# Strips Tour + Dist/Profit/Weight Ratio Packing
print("Strips Tour + Dist/P/W Ratio Packing")
t0 = time.time()
tour_strip = algos.tour_strip(instance)
items_strip = algos.items_dist_profit_weight_ratio(instance, tour_strip)
dt_strip = time.time() - t0

kctsp_strip = instance.evaluate_kctsp(tour_strip, items_strip, Kw)
ttp_strip = instance.evaluate_ttp(tour_strip, items_strip)
results.append(("Strips + Dist/P/W", dt_strip, kctsp_strip, ttp_strip))

# Z Order Tour + Dist/Profit/Weight Ratio Packing
print("Z Order Tour + Dist/P/W Ratio Packing")
t0 = time.time()
tour_z_order = algos.tour_z_order(instance)
items_z_order = algos.items_dist_profit_weight_ratio(instance, tour_z_order)
dt_z_order = time.time() - t0

kctsp_z_order = instance.evaluate_kctsp(tour_z_order, items_z_order, Kw)
ttp_z_order = instance.evaluate_ttp(tour_z_order, items_z_order)
results.append(("Z Order + Dist/P/W", dt_z_order, kctsp_z_order, ttp_z_order))

# NN + Dist/Profit/Weight Ratio (only if less than 5000 cities)
if instance.dimension <= 5000:
    print("Nearest Neighbor + Dist/P/W Ratio Packing")
    t0 = time.time()
    tour_nn = algos.tour_nearest_neighbor(instance, verbose=True)
    items_nn = algos.items_dist_profit_weight_ratio(instance, tour_nn)
    dt_nn = time.time() - t0

    kctsp_nn = instance.evaluate_kctsp(tour_nn, items_nn, Kw)
    ttp_nn = instance.evaluate_ttp(tour_nn, items_nn)
    results.append(("NN + Dist/P/W", dt_nn, kctsp_nn, ttp_nn))

# 2-Opt after Strips + Dist/Profit/Weight Ratio
print("2-Opt after Strips + Dist/P/W Ratio Packing")
t0 = time.time()
tour_2opt = algos.tour_2opt(instance, tour_strip, max_time_sec=30, verbose=True)
items_2opt = algos.items_dist_profit_weight_ratio(instance, tour_2opt)
dt_2opt = time.time() - t0

kctsp_2opt = instance.evaluate_kctsp(tour_2opt, items_2opt, Kw)
ttp_2opt = instance.evaluate_ttp(tour_2opt, items_2opt)
results.append(("Strips -> 2Opt + Dist/P/W", dt_2opt, kctsp_2opt, ttp_2opt))

# 2-Opt after Z Order + Dist/Profit/Weight Ratio
# print("2-Opt after Z Order + Dist/P/W Ratio Packing")
# t0 = time.time()
# tour_2opt = algos.tour_2opt(instance, tour_z_order, max_time_sec=30, verbose=True)
# items_2opt = algos.items_dist_profit_weight_ratio(instance, tour_2opt)
# dt_2opt = time.time() - t0

# kctsp_2opt = instance.evaluate_kctsp(tour_2opt, items_2opt, Kw)
# ttp_2opt = instance.evaluate_ttp(tour_2opt, items_2opt)
# results.append(("Z Order -> 2Opt + Dist/P/W", dt_2opt, kctsp_2opt, ttp_2opt))

# --- Table ---
print("\n" + "="*111)
print(f"{'ALGORITHM':<30} | {'TIME (s)':>12} | {'KCTSP SCORE':>30} | {'TTP SCORE':>30}")
print("="*111)

for name, dt, k_score, t_score in results:
    print(f"{name:<30} | {dt:12.4f} | {k_score:30.4f} | {t_score:30.4f}")

print("="*111)

# plot
# instance.plot_solution(tour_rnd, items_rnd, title="Heuristic Method: Random Tour + Random Packing (TTP)", sub_nodes_count=None, base_height=48, full_detail=True, objective='ttp', verbose=True)
# instance.plot_solution(tour_strip, items_strip, title="Heuristic Method: Strip Tour + Dist/Profit/Weight Ratio Packing (TTP)", sub_nodes_count=None, base_height=96, full_detail=False, objective='ttp', show=False, verbose=True)
# instance.plot_solution(tour_z_order, items_z_order, title="Heuristic Method: Z-Order Tour + Dist/Profit/Weight Ratio Packing (TTP)", sub_nodes_count=None, base_height=48, full_detail=True, objective='ttp', verbose=True)