from ttp_generator import TTPGenerator
from ttp_algorithms import *


if __name__ == "__main__":
    
    my_instance = TTPGenerator.create_random(
        n_cities=10, 
        n_items=100,
        max_items_per_city=100, 
        # capacity_factor=0.6,
        # renting_ratio=2.5
    )
    
    print(f"\n--- Instance Créée : {my_instance.name} ---")
    print(f"Dimensions: {my_instance.dimension} villes")
    print(f"{len(my_instance.items)} villes contenant des items")
    total_items = sum(len(items) for items in my_instance.items.values())
    print(f"Nombre d'items total: {total_items}")
    print(f"Capacité: {my_instance.capacity}")
    
    # vérif ville 1 (index 0)
    if 0 in my_instance.items:
        print("ERREUR: La ville 0 a des items !")
    else:
        print("OK: La ville 0 (Dépôt) est vide.")

    # vérif répartition
    counts = [len(items) for items in my_instance.items.values()]
    # print(f"Distribution des items par ville (pour celles qui en ont) : {counts}")

    # Solve with NN + PWR
    tour_nn = nearest_neighbor_tour(my_instance)
    items_pwr = items_by_profit_weight_ratio(my_instance)
    print(f"Score TTP (Nearest Neighbor + Profit/Weight Ratio): {my_instance.evaluate_ttp(tour_nn, items_pwr):.2f}")

    # Solve with NN + Smart Packing
    tour_nn_smart, items_nn_smart = solve_smart_greedy_packing(my_instance, tour_nn)
    print(f"Score TTP (Nearest Neighbor + Smart Packing): {my_instance.evaluate_ttp(tour_nn_smart, items_nn_smart):.2f}")
    
    # Solve with SA
    tour_sa, items_sa = solve_with_sa(my_instance, tour_nn, items_pwr, iterations=10000, T_start=100.0, T_end=0.01, algo_type='ttp')
    # my_instance.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False)