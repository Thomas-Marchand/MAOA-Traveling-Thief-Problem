from ttp_generator import TTPGenerator
from solve import solve_with_sa


if __name__ == "__main__":
    
    my_instance = TTPGenerator.create_random(
        n_cities=50, 
        n_items=50,
        max_items_per_city=2, 
        capacity_factor=0.6,
        renting_ratio=2.5
    )
    
    print(f"\n--- Instance Créée : {my_instance.name} ---")
    print(f"Dimensions: {my_instance.dimension} villes")
    print(f"Nombre d'items total: {len(my_instance.items)} villes contenant des items")
    print(f"Capacité: {my_instance.capacity}")
    
    # vérif ville 1 (index 0)
    if 0 in my_instance.items:
        print("ERREUR: La ville 0 a des items !")
    else:
        print("OK: La ville 0 (Dépôt) est vide.")

    # vérif répartition
    counts = [len(items) for items in my_instance.items.values()]
    # print(f"Distribution des items par ville (pour celles qui en ont) : {counts}")

    tour_sa, items_sa = solve_with_sa(my_instance, iterations=100000)
    my_instance.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False)