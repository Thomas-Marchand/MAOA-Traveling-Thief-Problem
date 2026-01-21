import math
import random
from ttp_instance import TTPInstance
import itertools
import pulp
import time
from ttp_algorithms import *

if __name__ == "__main__":
    print("\n\n\t\t*** TTP Solver ***")
    FILE = "data/a5_n4.ttp"
    # FILE = "data/generated_19_10.ttp"

    # FILE = "data/a280_n279_bounded-strongly-corr_01.ttp"
    # FILE = "data/a280_n1395_uncorr-similar-weights_05.ttp"
    # FILE = "data/a280_n2790_uncorr_10.ttp"

    # FILE = "data/fnl4461_n4460_bounded-strongly-corr_01.ttp"
    # FILE = "data/fnl4461_n22300_uncorr-similar-weights_05.ttp"
    # FILE = "data/fnl4461_n44600_uncorr_10.ttp"

    # FILE = "data/pla33810_n33809_bounded-strongly-corr_01.ttp"
    # FILE = "data/pla33810_n169045_uncorr-similar-weights_05.ttp"
    # FILE = "data/pla33810_n338090_uncorr_10.ttp"
    
    inst = TTPInstance(FILE)
    print("Loaded",inst)




    # 1.1: Linéaire
    print("\n=== Résolution KCTSP (Linéaire) ===")

    # Kw = 0.0001
    # Kw = 0.01
    Kw = 1

    # Random
    # tour_rand, items_rand = solve_random_tour(inst)
    # print(f"Score KCTSP (aléatoire): {inst.evaluate_kctsp(tour_rand, items_rand, Kw=Kw):.2f}")
    # print(inst.evaluate_kctsp(tour_rand, items_rand, Kw=Kw))
    # inst.plot_solution(tour_rand, items_rand, title="Méthode Baseline: Tour Aléatoire + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # Nearest Neighbor + items by profit/weight ratio
    tour_nn = nearest_neighbor_tour(inst)
    items_pwr = items_by_profit_weight_ratio(inst)
    print(f"Score KCTSP (Nearest Neighbor): {inst.evaluate_kctsp(tour_nn, items_pwr, Kw=Kw):.2f}")
    # inst.plot_solution(tour_nn, items_pwr, title="Méthode Heuristique: Nearest Neighbor + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # Nearest Neighbor with Dist P/W Packing
    tour_smart, items_smart = solve_items_dist_profit_weight_ratio(inst, tour_nn)
    print(f"Score KCTSP (Nearest Neighbor + Dist P/W Packing): {inst.evaluate_kctsp(tour_smart, items_smart, Kw=Kw):.2f}")
    # inst.plot_solution(tour_smart, items_smart, title="Méthode Heuristique: Nearest Neighbor + Dist P/W Packing + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # 2-Opt + Dist P/W Packing
    tour_2opt_100 = get_2opt_tour(inst, tour_nn, max_time_sec=60)
    _, items_2opt_100 = solve_items_dist_profit_weight_ratio(inst, tour_2opt_100)
    print(f"Score KCTSP (2-Opt(100 it) + Dist P/W Packing): {inst.evaluate_kctsp(tour_2opt_100, items_2opt_100, Kw=Kw):.2f}")
    # tour_2opt_10k = get_2opt_tour(inst, tour_2opt_100, max_time_sec=600)
    # _, items_2opt_10k = solve_items_dist_profit_weight_ratio(inst, tour_2opt_10k)
    # print(f"Score KCTSP (2-Opt(10k it) + Dist P/W Packing): {inst.evaluate_kctsp(tour_2opt_10k, items_2opt_10k, Kw=Kw)}")
    # inst.plot_solution(tour_2opt_10k, items_2opt_10k, title="Méthode Heuristique: 2-Opt + Dist P/W Packing (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # Bit Flip Packing
    tour_bitflip, items_bitflip = solve_bitflip_packing(inst, tour_2opt_100, items_2opt_100, algo_type='kctsp', Kw=Kw, max_time_sec=60)
    print(f"Score KCTSP (2-Opt(100 it) + Bit Flip Packing): {inst.evaluate_kctsp(tour_bitflip, items_bitflip, Kw=Kw):.2f}")
    # inst.plot_solution(tour_bitflip, items_bitflip, title="Méthode Heuristique: 2-Opt + Bit Flip (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    
    # pulp PL
    # tour_lp, items_lp = solve_kctsp_pulp(inst, Kw=Kw, time_limit=300, solver='CBC', verbose=True)
    # tour_lp, items_lp = solve_kctsp_pulp(inst, Kw=Kw, time_limit=300, solver='GUROBI', verbose=True)
    # print(inst.evaluate_kctsp(tour_lp, items_lp, Kw=Kw))
    # inst.plot_solution(tour_lp, items_lp, title="Méthode Exacte: PLNE (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # pulp PL Litterature
    # tour_lp_lit, items_lp_lit = solve_kctsp_pulp_literature(inst, Kw=Kw, time_limit=300, solver='CBC', verbose=True)
    # tour_lp_lit, items_lp_lit = solve_kctsp_pulp_literature(inst, Kw=Kw, time_limit=300, solver='GUROBI', verbose=True)
    # print(inst.evaluate_kctsp(tour_lp_lit, items_lp_lit, Kw=Kw))
    # inst.plot_solution(tour_lp_lit, items_lp_lit, title="Méthode Exacte: PLNE Litterature (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)

    # brute force
    # LIMIT_BF = 8
    # tour_bf, items_bf = solve_with_brute_force(inst, limit_nodes=LIMIT_BF, objective='kctsp', Kw=Kw)
    # inst.plot_solution(tour_bf, items_bf, title="Méthode Exacte: BRUTE FORCE (KCTSP)", sub_nodes_count=LIMIT_BF, base_height=12, full_detail=False, objective='kctsp', Kw=Kw)
    # exit(0)


    # 1.2: Non-Linéaire
    print("\n=== Résolution TTP (Non-Linéaire) ===")

    # Random
    tour_rand, items_rand = solve_random_tour(inst)
    print(f"Score TTP (aléatoire): {inst.evaluate_ttp(tour_rand, items_rand):.2f}")
    # inst.plot_solution(tour_rand, items_rand, title="Méthode Baseline: Tour Aléatoire + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Nearest Neighbor
    print(f"Score TTP (Nearest Neighbor): {inst.evaluate_ttp(tour_nn, items_pwr):.2f}") # identique au KCTSP
    # inst.plot_solution(tour_nn, items_pwr, title="Méthode Heuristique: Nearest Neighbor + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # NN with Dist P/W Packing
    print(f"Score TTP (Nearest Neighbor + Dist P/W Packing): {inst.evaluate_ttp(tour_smart, items_smart):.2f}")
    # inst.plot_solution(tour_smart, items_smart, title="Méthode Heuristique: Nearest Neighbor + Dist P/W Packing (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # 2-Opt + Dist P/W Packing
    print(f"Score TTP (2-Opt(100 it) + Dist P/W Packing): {inst.evaluate_ttp(tour_2opt_100, items_2opt_100):.2f}")
    # print(f"Score TTP (2-Opt(10k it) + Dist P/W Packing): {inst.evaluate_ttp(tour_2opt_10k, items_2opt_10k):.2f}")
    # inst.plot_solution(tour_2opt_100, items_2opt_100, title="Méthode Heuristique: 2-Opt(100 it) + Dist P/W Packing (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Bit Flip Packing after 2-Opt + Dist P/W Packing
    tour_bitflip, items_bitflip = solve_bitflip_packing(inst, tour_2opt_100, items_2opt_100, algo_type='ttp', max_time_sec=60)
    print(f"Score TTP (2-Opt(100 it) + Bit Flip Packing): {inst.evaluate_ttp(tour_bitflip, items_bitflip):.2f}")
    # inst.plot_solution(tour_bitflip, items_bitflip, title="Méthode Heuristique: 2-Opt + Bit Flip Packing (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Simulated Annealing
    iterations = 10000
    # tour_sa, items_sa = solve_with_sa(inst, iterations=iterations, T_start=100.0, T_end=0.01) # utilise tour basé sur l'ordre des indices des villes. Bon résultat mais probablement pas bien
    # print(f"Score TTP (Simulated Annealing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_rand, items_rand, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Random): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_nn, items_pwr, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Nearest Neighbor): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_smart, items_smart, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Nearest Neighbor + Dist P/W Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_2opt_100, items_2opt_100, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from 2-Opt(100 it) + Dist P/W Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_2opt_10k, items_2opt_10k, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from 2-Opt(10k it) + Dist P/W Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")

    # From Bit Flip Packing after 2-Opt + Dist P/W Packing
    # tour_sa, items_sa = solve_with_sa(inst, tour_bitflip, items_bitflip, iterations=iterations, T_start=2.0, T_end=0.001, algo_type='ttp')
    # print(f"Score TTP (Simulated Annealing - from Bit Flip Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # inst.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # From NN & PWR
    # tour_sa, items_sa = solve_with_sa(inst, tour_nn, items_pwr, iterations=iterations, T_start=2.0, T_end=0.001, algo_type='ttp')
    # print(f"Score TTP (Simulated Annealing - from Nearest Neighbor & Profit Weight Ratio): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # inst.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # new SA with 1s budget
    tour_sa, items_sa = solve_with_sa(inst, tour_nn, items_pwr, max_time_sec=1.0, algo_type='ttp', verbose=True)
    print(f"Score TTP (Simulated Annealing 1s - from Nearest Neighbor & Profit Weight Ratio): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    inst.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # new SA with 1s budget from bit flip packing after 2-opt + Dist P/W Packing
    tour_sa, items_sa = solve_with_sa(inst, tour_bitflip, items_bitflip, max_time_sec=1.0, algo_type='ttp', verbose=True)
    print(f"Score TTP (Simulated Annealing 1s - from Bit Flip Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")

    # Brute Force
    LIMIT_BF = 8
    # tour_bf, items_bf = solve_with_brute_force(inst, limit_nodes=LIMIT_BF)
    # inst.plot_solution(tour_bf, items_bf, title="Méthode Exacte: BRUTE FORCE (TTP)", sub_nodes_count=LIMIT_BF)