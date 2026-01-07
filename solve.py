import math
import random
from ttp_instance import TTPInstance
import itertools
import pulp
import time


def solve_random_tour(instance):
    """ Random et Greedy packing """
    tour = list(range(instance.dimension))
    cities_to_shuffle = tour[1:]
    random.shuffle(cities_to_shuffle)
    tour[1:] = cities_to_shuffle
    collected = set()
    current_weight = 0
    all_items = []
    for node_idx, items in instance.items.items():
        for it in items:
            all_items.append(it)
    all_items.sort(key=lambda x: x['p']/x['w'], reverse=True)
    for it in all_items:
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
    
    return tour, collected


def solve_nearest_neighbor_tour(instance):
    """ Nearest Neighbor Heuristic et Greedy packing """
    n = instance.dimension
    unvisited = set(range(1, n))
    tour = [0]
    current_city = 0
    while unvisited:
        print(f"NN - Remaining: {len(unvisited)}      \r", end="")
        next_city = min(unvisited, key=lambda city: instance.dist(current_city, city))
        tour.append(next_city)
        unvisited.remove(next_city)
        current_city = next_city

    collected = set()
    current_weight = 0
    all_items = []
    for node_idx, items in instance.items.items():
        for i, it in enumerate(items):
            print(f"Adding item: {i}/{len(items)}     \r", end="")
            all_items.append(it)
    all_items.sort(key=lambda x: x['p']/x['w'], reverse=True)
    for i, it in enumerate(all_items):
        print(f"Considering item: {i}/{len(all_items)}     \r", end="")
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
    
    return tour, collected


def solve_smart_greedy_packing(instance, tour):
    """ Conserve le tour donné (ex: NN), mais optimise le sac à dos en prenant en compte la distance restante jusqu'à la fin """
    n = len(tour)
    
    dist_to_end = {} # distances du sommet v jusqu'au dépôt en suivant le reste du tour
    current_distance = 0
    
    cycle = tour if tour[-1] == tour[0] else tour + [tour[0]] # fermer le cycle si besoin
    
    accumulated_dist = 0
    for i in range(len(cycle) - 2, -1, -1): # de la fin vers le début
        u = cycle[i]
        v = cycle[i+1]
        d = instance.dist(u, v)
        accumulated_dist += d
        dist_to_end[u] = accumulated_dist
    all_items_with_score = []
    eps = 1.0
    for city_idx, items in instance.items.items():
        if city_idx not in dist_to_end: continue # Cas ville non visitée (ne devrait pas arriver)
        d_rem = dist_to_end[city_idx]
        
        for item in items:
            # Heuristique: Un objet est bon s'il a bcp de profit, peu de poids et qu'on le porte sur une petite distance.
            score = item['p'] / (item['w'] * (d_rem + eps)) # P / (W * D)
            all_items_with_score.append({'item': item, 'score': score})
    all_items_with_score.sort(key=lambda x: x['score'], reverse=True)
    collected = set()
    current_weight = 0
    
    for entry in all_items_with_score:
        it = entry['item']
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
            
    return tour, collected



def solve_2opt_tour(instance, tour, max_time_sec=60):
    """ Génère un tour avec NN puis l'améliore avec 2-Opt (décroisement des arêtes), puis applique le Smart Packing"""
    if not tour:
        tour, _ = solve_nearest_neighbor_tour(instance)
    if tour[0] == tour[-1]: # normalement pas besoin
        tour.pop()
    
    n = len(tour)
    improved = True
    iteration = 0
    start_time = time.time()
    # Local Search (2-Opt): on essaie d'échanger les arêtes (i, i+1) et (j, j+1) par (i, j) et (i+1, j+1)
    while improved:
        improved = False
        iteration += 1
        for i in range(1, n - 1): # ville 0 fixe
            print(f"2-Opt It {iteration:2d}, {time.time() - start_time:.1f}/{max_time_sec}s, {i:2d}/{n-2}        \r", end="")
            for j in range(i + 1, n):
                if j - i == 1: continue # arêtes adjacentes
                
                # Coût actuel : dist(i-1, i) + dist(j, j+1)
                u1, v1 = tour[i-1], tour[i]
                u2, v2 = tour[j], tour[(j+1)%n] # mod pour gérer le retour au début
                
                d_current = instance.dist(u1, v1) + instance.dist(u2, v2)
                
                # Coût après échange : dist(i-1, j) + dist(i, j+1)
                d_new = instance.dist(u1, u2) + instance.dist(v1, v2)
                
                if d_new < d_current:
                    tour[i:j+1] = reversed(tour[i:j+1]) # swap i et j
                    improved = True
                    break # on repart du début
            if improved: break

        if time.time() - start_time >= max_time_sec:
            improved = False

    return solve_smart_greedy_packing(instance, tour)


def solve_packing_local_search(instance, tour, collected_items_list, algo_type='ttp', Kw=None, max_time_sec=60):
    """
    Optimise le choix des objets (Bit-Flip) pour un tour fixe.
    algo_type: 'ttp' (défaut) ou 'kctsp'.
    Kw: Obligatoire si algo_type='kctsp'.
    """
    
    if algo_type == 'kctsp':
        if Kw is None: raise ValueError("Kw doit être fourni pour le KCTSP")
        calc_score = lambda t, c: instance.evaluate_kctsp(t, c, Kw)
    else:
        calc_score = lambda t, c: instance.evaluate_ttp(t, c)

    current_collected = set(collected_items_list)
    best_score = calc_score(tour, current_collected)
    
    all_items_refs = []
    for city_idx, items in instance.items.items():
        for item in items:
            all_items_refs.append(item)
            
    improved = True
    iteration_count = 0
    start_time = time.time()
    
    while improved:
        improved = False
        iteration_count += 1
        random.shuffle(all_items_refs) # éviter les biais
        
        for i, item in enumerate(all_items_refs):
            print(f"PLS It {iteration_count}, {time.time() - start_time:.1f}/{max_time_sec}s - Item {i+1}/{len(all_items_refs)} - Best: {best_score:.2f}           \r", end="")
            item_id = item['id']
            original_state_in = item_id in current_collected
            
            # Tentative de Flip (Ajout ou Retrait)
            if original_state_in:
                current_collected.remove(item_id)
            else:
                current_collected.add(item_id)
            
            new_score = calc_score(tour, current_collected)
            
            if new_score > best_score: # garder le changement
                best_score = new_score
                improved = True
            else:
                if original_state_in:
                    current_collected.add(item_id)
                else:
                    current_collected.remove(item_id)
            
            # Vérification du temps
            if time.time() - start_time >= max_time_sec:
                improved = False
                break
                    
    return tour, current_collected



# Brute force (TTP - Enumeration complète)
def solve_with_brute_force(instance, limit_nodes=None, verbose=True, objective='ttp', Kw=None):
    """ Tries all possible tours and item selections. O(n! * 2^m), n=cities, m=items """
    if verbose: print(f"\n--- Lancement Brute Force ({objective.upper()}) sur {instance.dimension} villes ---")

    if limit_nodes is None:
        n = instance.dimension
    else:
        n = min(limit_nodes, instance.dimension)
    nodes = list(range(n))

    all_items = []
    for node_idx in nodes:
        if node_idx in instance.items:
            for item in instance.items[node_idx]:
                all_items.append(item)
    
    m = len(all_items)
    n_total_solutions = math.factorial(n-1) * 2**m
    print(f"Total de solutions: {n_total_solutions}")
    
    if n_total_solutions > 1e8:
        response = input("WARNING: Instance trop grande pour brute force - Continuer ? (y/n): ")
        if response.lower() != 'y':
            return list(range(n)), []
    
    best_score = -float('inf')
    best_tour = None
    best_items = None
    
    other_cities = [i for i in nodes if i != 0]
    total_tours = math.factorial(len(other_cities))
    
    tour_count = 0

    permutations = itertools.permutations(other_cities)
    
    for perm in permutations:
        tour = [0] + list(perm)
        for item_mask in range(2**m): # item selection
            selected_items = set()
            total_weight = 0            
            for i, item in enumerate(all_items):
                if item_mask & (1 << i): # check if bit i is set
                    selected_items.add(item['id'])
                    total_weight += item['w']
            
            if total_weight > instance.capacity:
                continue # over capacity: skip
            
            if objective == 'kctsp':
                score = instance.evaluate_kctsp(tour, selected_items, Kw=Kw)
            else:
                score = instance.evaluate_ttp(tour, selected_items)
            if score > best_score:
                best_score = score
                best_tour = tour.copy()
                best_items = selected_items.copy()
        
        tour_count += 1
        if verbose: print(f"Progress: {tour_count}/{total_tours} tours tested ({100*tour_count/total_tours:.1f}%)\r", end="")
    
    print(f"\nScore {objective.upper()} (brute force): {best_score:.2f}     ")
    return best_tour, best_items



def solve_kctsp_pulp(instance, Kw=1.0, time_limit=60, verbose=True):
    """ Résolution exacte du KCTSP via PLNE (Pulp) """
    if verbose: print(f"\n--- Lancement PLNE (KCTSP) avec Pulp ---")
    
    prob = pulp.LpProblem("KCTSP_Problem", pulp.LpMaximize)
    n = instance.dimension
    cities = list(range(n))
    M_weight = instance.capacity * 1.5 # big M
    
    # --- VARIABLES ---
    # x[i][j] : 1 si arc i->j
    x = pulp.LpVariable.dicts("x", (cities, cities), cat='Binary')
    # y[(i, k_idx)] : 1 si item k de la ville i est pris
    y = {}
    item_map = {} 
    for i in cities:
        if i in instance.items:
            for k_idx, item in enumerate(instance.items[i]):
                y[(i, k_idx)] = pulp.LpVariable(f"y_{i}_{k_idx}", cat='Binary')
                item_map[(i, k_idx)] = item
    # w[i] : Poids accumulé dans le véhicule après avoir quitté la ville i
    w = pulp.LpVariable.dicts("w", cities, lowBound=0, upBound=instance.capacity, cat='Continuous')
    # f[i][j] : Poids transporté sur l'arc i->j.
    # Si x[i][j]=1, f[i][j] = w[i]. Sinon 0
    f = pulp.LpVariable.dicts("f", (cities, cities), lowBound=0, upBound=instance.capacity, cat='Continuous')
    # u[i] : MTZ subtour elimination
    u = pulp.LpVariable.dicts("u", cities, lowBound=0, upBound=n, cat='Integer')


    # --- OBJECTIVE FUNCTION ---    
    total_profit = pulp.lpSum([item_map[key]['p'] * val for key, val in y.items()])
    # Coût de transport = Kw * distance * poids transporté sur l'arc
    transport_cost = pulp.lpSum([Kw * instance.dist(i, j) * f[i][j] for i in cities for j in cities if i != j])
    prob += total_profit - transport_cost

    # --- CONSTRAINTS ---
    # TSP
    for i in cities:
        prob += pulp.lpSum([x[i][j] for j in cities if i != j]) == 1
        prob += pulp.lpSum([x[j][i] for j in cities if i != j]) == 1
    # Élimination des sous-tours (MTZ)
    prob += u[0] == 0
    for i in range(1, n):
        for j in range(1, n):
            if i != j:
                prob += u[i] - u[j] + n * x[i][j] <= n - 1
    # Initialisation du poids
    prob += w[0] == 0  
    # w[j] = w[i] + poids_ramassé_à_j  (si x[i][j] == 1) (cumul des poids)
    for j in cities:
        if j == 0: continue # On ne met pas à jour le dépôt (déjà fixé à 0)
        # Poids ramassé à la ville j (Somme des w_k * y_jk)
        weight_picked_at_j = 0
        if j in instance.items:
            weight_picked_at_j = pulp.lpSum([item_map[(j, k)]['w'] * y[(j, k)] for k in range(len(instance.items[j])) if (j, k) in y])
        for i in cities:
            if i != j:
                # Contraintes Big M pour linéariser : w[j] == w[i] + picked_j
                # w[j] >= (w[i] + picked) - M(1-x)
                prob += w[j] >= w[i] + weight_picked_at_j - M_weight * (1 - x[i][j])
                # w[j] <= (w[i] + picked) + M(1-x)
                prob += w[j] <= w[i] + weight_picked_at_j + M_weight * (1 - x[i][j])
    # f[i][j] est le coût sur l'arc. Il transporte le poids w[i] (ce qu'on a en sortant de i)
    for i in cities:
        for j in cities:
            if i != j:
                # Si x[i][j] = 1, alors f[i][j] = w[i]
                prob += f[i][j] >= w[i] - M_weight * (1 - x[i][j])
                prob += f[i][j] <= w[i] + M_weight * (1 - x[i][j])
                # Si x[i][j] = 0, f[i][j] doit être 0
                prob += f[i][j] <= instance.capacity * x[i][j]

    # Capacité globale
    total_weight_picked = pulp.lpSum([item_map[key]['w'] * val for key, val in y.items()])
    prob += total_weight_picked <= instance.capacity

    # --- RESOLUTION ---
    # solver = pulp.GUROBI(msg=verbose, timeLimit=time_limit)
    solver = pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit)
    prob.solve(solver)
    status = pulp.LpStatus[prob.status]
    if verbose: print(f"Status PLNE: {status}")
    if status == 'Optimal':
        # reconstruction du tour
        tour = [0]
        current = 0
        while True:
            found_next = False
            for j in cities:
                if current != j and pulp.value(x[current][j]) > 0.9:
                    if j == 0:
                        break
                    tour.append(j)
                    current = j
                    found_next = True
                    break
            if not found_next: break
        # reconstruction items collectés
        collected = []
        for key, var in y.items():
            if pulp.value(var) > 0.9:
                collected.append(item_map[key]['id'])
        obj_val = pulp.value(prob.objective)
        if verbose: print(f"Objective Value: {obj_val}")
        return tour, collected
    else:
        return None, None



# Simulated Annealing (TTP, Non Linéaire içi)
def solve_with_sa(instance, initial_tour=None, initial_items=None, iterations=5000, T_start=100.0, T_end=0.001, verbose=True):
    """ Simulated Annealing pour TTP (tour + packing) """
    if verbose: print(f"\n--- Lancement Simulated Annealing (TTP) sur {instance.dimension} villes ---")
    
    n = instance.dimension
    
    if initial_tour is None or len(initial_tour) != n:
        tour = list(range(n))
    else:
        tour = list(initial_tour)
        
    all_items = []
    for node_idx, items in instance.items.items():
        for it in items:
            all_items.append(it)
    all_items.sort(key=lambda x: x['p']/x['w'], reverse=True)
    
    if initial_items is None:
        # Packing glouton
        collected_set = set()
        current_w = 0
        for it in all_items:
            if current_w + it['w'] <= instance.capacity * 0.5: # Remplir 50%
                collected_set.add(it['id'])
                current_w += it['w']
    else:
        collected_set = set(initial_items)
            
    score = instance.evaluate_ttp(tour, collected_set)
    best_tour = list(tour)
    best_collected = set(collected_set)
    best_score = score
    
    # Paramètres SA avec température dynamique
    # Log scale schedule: T = T_start * (T_end/T_start)^(i/iterations)
    
    if verbose: print(f"(Score Initial: {score:.2f}, T schedule: {T_start} -> {T_end}, {iterations} iterations)")
    
    for i in range(iterations):
        T = T_start * (T_end / T_start) ** (i / iterations)
        if verbose: print(f"It {i+1}/{iterations} - T={T:.4f} - Current Score: {score:.2f} - Best Score: {best_score:.2f}      \r", end="")

        new_tour = list(tour)
        new_collected = set(collected_set)
        if random.random() < 0.5: # 2-opt
            idx1, idx2 = random.sample(range(1, n), 2) # La ville 0 reste fixe
            new_tour[idx1], new_tour[idx2] = new_tour[idx2], new_tour[idx1]
        
        if random.random() < 0.5 and all_items: # flip item
            item_to_flip = random.choice(all_items)
            
            if item_to_flip['id'] in new_collected:
                new_collected.remove(item_to_flip['id'])
            else:
                # (calcul du poids actuel peut être optimisé en calculant le changement)
                current_total_weight = sum(it['w'] for it in all_items if it['id'] in new_collected)
                if current_total_weight + item_to_flip['w'] <= instance.capacity:
                    new_collected.add(item_to_flip['id'])

        new_score = instance.evaluate_ttp(new_tour, new_collected)
        if new_score > score or random.random() < math.exp((new_score - score) / T):
            tour = new_tour
            collected_set = new_collected
            score = new_score
            if score > best_score:
                best_score = score
                best_tour = list(tour)
                best_collected = set(collected_set)
    print()
    return best_tour, best_collected

# MAIN
if __name__ == "__main__":
    print("\n\n\t\t*** TTP Solver ***")
    FILE = "data/a5_n4.ttp"
    # FILE = "data/generated_19_10.ttp"

    # FILE = "data/a280_n279_bounded-strongly-corr_01.ttp"
    FILE = "data/a280_n1395_uncorr-similar-weights_05.ttp"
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

    Kw = 0.0001

    # Random
    tour_rand, items_rand = solve_random_tour(inst)
    print(f"Score KCTSP (aléatoire): {inst.evaluate_kctsp(tour_rand, items_rand, Kw=Kw):.2f}")
    # print(inst.evaluate_kctsp(tour_rand, items_rand, Kw=Kw))
    # inst.plot_solution(tour_rand, items_rand, title="Méthode Baseline: Tour Aléatoire + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    # Nearest Neighbor
    tour_nn, items_nn = solve_nearest_neighbor_tour(inst)
    print(f"Score KCTSP (Nearest Neighbor): {inst.evaluate_kctsp(tour_nn, items_nn, Kw=Kw):.2f}")
    # inst.plot_solution(tour_nn, items_nn, title="Méthode Heuristique: Nearest Neighbor + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    # Nearest Neighbor with Backward Items
    tour_smart, items_smart = solve_smart_greedy_packing(inst, tour_nn)
    print(f"Score KCTSP (Nearest Neighbor + Backward Items): {inst.evaluate_kctsp(tour_smart, items_smart, Kw=Kw):.2f}")
    # inst.plot_solution(tour_smart, items_smart, title="Méthode Heuristique: Nearest Neighbor + Backward Items + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    # 2-Opt + Smart Packing
    tour_2opt_100, items_2opt_100 = solve_2opt_tour(inst, tour_nn, max_time_sec=60)
    print(f"Score KCTSP (2-Opt(100 it) + Smart Packing): {inst.evaluate_kctsp(tour_2opt_100, items_2opt_100, Kw=Kw):.2f}")
    # tour_2opt_10k, items_2opt_10k = solve_2opt_tour(inst, max_iterations=10000)
    # print(f"Score KCTSP (2-Opt(10k it) + Smart Packing): {inst.evaluate_kctsp(tour_2opt_10k, items_2opt_10k, Kw=Kw)}")
    # inst.plot_solution(tour_2opt_10k, items_2opt_10k, title="Méthode Heuristique: 2-Opt + Smart Packing (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    # Packing local search
    tour_pls, items_pls = solve_packing_local_search(inst, tour_2opt_100, items_2opt_100, algo_type='kctsp', Kw=Kw, max_time_sec=60)
    print(f"Score KCTSP (2-Opt(100 it) + Packing Local Search): {inst.evaluate_kctsp(tour_pls, items_pls, Kw=Kw):.2f}")
    # inst.plot_solution(tour_pls, items_pls, title="Méthode Heuristique: 2-Opt + Packing Local Search (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    
    # pulp PL
    # tour_lp, items_lp = solve_kctsp_pulp(inst, Kw=Kw, time_limit=300)
    # print(inst.evaluate_kctsp(tour_lp, items_lp, Kw=Kw))
    # inst.plot_solution(tour_lp, items_lp, title="Méthode Exacte: PLNE (KCTSP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='kctsp')

    # brute force
    LIMIT_BF = 8
    # tour_bf, items_bf = solve_with_brute_force(inst, limit_nodes=LIMIT_BF, objective='kctsp', Kw=Kw)
    # inst.plot_solution(tour_bf, items_bf, title="Méthode Exacte: BRUTE FORCE (KCTSP)", sub_nodes_count=LIMIT_BF, base_height=12, full_detail=False, objective='kctsp')


    # 1.2: Non-Linéaire
    print("\n=== Résolution TTP (Non-Linéaire) ===")

    # Random
    tour_rand, items_rand = solve_random_tour(inst)
    print(f"Score TTP (aléatoire): {inst.evaluate_ttp(tour_rand, items_rand):.2f}")
    # inst.plot_solution(tour_rand, items_rand, title="Méthode Baseline: Tour Aléatoire + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Nearest Neighbor
    print(f"Score TTP (Nearest Neighbor): {inst.evaluate_ttp(tour_nn, items_nn):.2f}") # identique au KCTSP
    # inst.plot_solution(tour_nn, items_nn, title="Méthode Heuristique: Nearest Neighbor + Packing Glouton", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # NN with smart packing
    print(f"Score TTP (Nearest Neighbor + Smart Packing): {inst.evaluate_ttp(tour_smart, items_smart):.2f}")
    # inst.plot_solution(tour_smart, items_smart, title="Méthode Heuristique: Nearest Neighbor + Smart Packing (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # 2-Opt + Smart Packing
    print(f"Score TTP (2-Opt(100 it) + Smart Packing): {inst.evaluate_ttp(tour_2opt_100, items_2opt_100):.2f}")
    # print(f"Score TTP (2-Opt(10k it) + Smart Packing): {inst.evaluate_ttp(tour_2opt_10k, items_2opt_10k):.2f}")
    # inst.plot_solution(tour_2opt_100, items_2opt_100, title="Méthode Heuristique: 2-Opt(100 it) + Smart Packing (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Packing local search after 2-Opt + Smart Packing
    tour_pls, items_pls = solve_packing_local_search(inst, tour_2opt_100, items_2opt_100, algo_type='ttp', max_time_sec=60)
    print(f"Score TTP (2-Opt(100 it) + Packing Local Search): {inst.evaluate_ttp(tour_pls, items_pls):.2f}")
    # inst.plot_solution(tour_pls, items_pls, title="Méthode Heuristique: 2-Opt + Packing Local Search (TTP)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')


    # Simulated Annealing
    iterations = 10000
    # tour_sa, items_sa = solve_with_sa(inst, iterations=iterations, T_start=100.0, T_end=0.01) # utilise tour basé sur l'ordre des indices des villes. Bon résultat mais probablement pas bien
    # print(f"Score TTP (Simulated Annealing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_rand, items_rand, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Random): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_nn, items_nn, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Nearest Neighbor): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_smart, items_smart, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from Nearest Neighbor + Smart Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_2opt_100, items_2opt_100, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from 2-Opt(100 it) + Smart Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    # tour_sa, items_sa = solve_with_sa(inst, tour_2opt_10k, items_2opt_10k, iterations=iterations, T_start=100.0, T_end=0.01)
    # print(f"Score TTP (Simulated Annealing - from 2-Opt(10k it) + Smart Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")

    # From Packing Local Search + 2-Opt + Smart Packing
    tour_sa, items_sa = solve_with_sa(inst, tour_pls, items_pls, iterations=iterations, T_start=2.0, T_end=0.001)
    print(f"Score TTP (Simulated Annealing - from Local Search Packing): {inst.evaluate_ttp(tour_sa, items_sa):.2f}")
    inst.plot_solution(tour_sa, items_sa, title="Méthode Heuristique: SIMULATED ANNEALING (TTP, Full Instance)", sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp')

    # Brute Force
    LIMIT_BF = 8
    # tour_bf, items_bf = solve_with_brute_force(inst, limit_nodes=LIMIT_BF)
    # inst.plot_solution(tour_bf, items_bf, title="Méthode Exacte: BRUTE FORCE (TTP)", sub_nodes_count=LIMIT_BF)