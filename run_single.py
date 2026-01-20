import time
from ttp_instance import TTPInstance
import ttp_algorithms as algos

FILE = "data/fnl4461_n44600_uncorr_10.ttp"
Kw = 1.0

instance = TTPInstance(FILE)

print(f"Instance: {instance.name} | Dimensions: {instance.dimension} cities, {len(instance.items)} items")
print("-" * 100)

results = []

# --- Algorithms ---
# Random
print("Random Tour + Greedy Packing")
t0 = time.time()
tour_rnd, items_rnd = algos.solve_random_tour(instance)
dt_rnd = time.time() - t0

kctsp_rnd = instance.evaluate_kctsp(tour_rnd, items_rnd, Kw)
ttp_rnd = instance.evaluate_ttp(tour_rnd, items_rnd)
results.append(("Random + Greedy", dt_rnd, kctsp_rnd, ttp_rnd))

# NN + Dist/Profit/Weight Ratio
print("Nearest Neighbor + Dist/P/W Ratio Packing")
t0 = time.time()
tour_nn = algos.nearest_neighbor_tour(instance, verbose=True)
tour_nn, items_nn = algos.solve_items_dist_profit_weight_ratio(instance, tour_nn)
dt_nn = time.time() - t0

kctsp_nn = instance.evaluate_kctsp(tour_nn, items_nn, Kw)
ttp_nn = instance.evaluate_ttp(tour_nn, items_nn)
results.append(("NN + Dist/P/W", dt_nn, kctsp_nn, ttp_nn))

# SA (1s)
print("Simulated Annealing (1s)")

t0 = time.time()
tour_sa_k, items_sa_k = algos.solve_with_sa(instance, initial_tour=tour_nn, initial_items=items_nn, max_time_sec=1.0, algo_type='kctsp', Kw=Kw, verbose=True)
dt_sa_k = time.time() - t0
kctsp_sa_best = instance.evaluate_kctsp(tour_sa_k, items_sa_k, Kw)

t0 = time.time()
tour_sa_t, items_sa_t = algos.solve_with_sa(instance, initial_tour=tour_nn, initial_items=items_nn, max_time_sec=1.0, algo_type='ttp', verbose=True)
dt_sa_t = time.time() - t0
ttp_sa_best = instance.evaluate_ttp(tour_sa_t, items_sa_t)

results.append(("SA (1s)", (dt_sa_k + dt_sa_t) / 2, kctsp_sa_best, ttp_sa_best)) # avg time

# --- Table ---
print("\n" + "="*111)
print(f"{'ALGORITHM':<30} | {'TIME (s)':>12} | {'KCTSP SCORE':>30} | {'TTP SCORE':>30}")
print("="*111)

for name, dt, k_score, t_score in results:
    print(f"{name:<30} | {dt:12.4f} | {k_score:30.4f} | {t_score:30.4f}")

print("="*111)