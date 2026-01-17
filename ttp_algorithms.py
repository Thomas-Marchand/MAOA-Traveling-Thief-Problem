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
    random.shuffle(all_items) # Random
    # all_items.sort(key=lambda x: x['p']/x['w'], reverse=True) # Greedy
    for it in all_items:
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
    return tour, collected

def nearest_neighbor_tour(instance, verbose=False):
    """ Nearest Neighbor Heuristic """
    n = instance.dimension
    unvisited = set(range(1, n))
    tour = [0]
    current_city = 0
    while unvisited:
        if verbose:
            print(f"NN - Remaining: {len(unvisited)}      \r", end="")
        next_city = min(unvisited, key=lambda city: instance.dist(current_city, city))
        tour.append(next_city)
        unvisited.remove(next_city)
        current_city = next_city
    
    return tour

# TODO: enlever la fonction vu que son comportement est divisé en 2 fonctions, Je ne l'ai pas enlevée pour éviter de casser le code dans compare_algos.py
def solve_nearest_neighbor_tour(instance, verbose=False):
    """ Nearest Neighbor Heuristic et Greedy packing """
    n = instance.dimension
    unvisited = set(range(1, n))
    tour = [0]
    current_city = 0
    while unvisited:
        if verbose:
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
            if verbose:
                print(f"Adding item: {i}/{len(items)}     \r", end="")
            all_items.append(it)
    all_items.sort(key=lambda x: x['p']/x['w'], reverse=True)
    for i, it in enumerate(all_items):
        if verbose:
            print(f"Considering item: {i}/{len(all_items)}     \r", end="")
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
    
    return tour, collected

def items_by_profit_weight_ratio(instance, verbose=False):
    """ Retourne la section des items triés par ratio profit/poids """
    collected = set()
    current_weight = 0
    all_items = []
    for node_idx, items in instance.items.items():
        for i, it in enumerate(items):
            if verbose:
                print(f"Adding item: {i}/{len(items)}     \r", end="")
            all_items.append(it)
    all_items.sort(key=lambda x: x['p']/x['w'], reverse=True)
    for i, it in enumerate(all_items):
        if verbose:
            print(f"Considering item: {i}/{len(all_items)}     \r", end="")
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']

    return collected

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



def get_2opt_tour(instance, tour, max_time_sec=60, verbose=False):
    """ Génère un tour avec NN puis l'améliore avec 2-Opt (décroisement des arêtes)"""
    if not tour:
        tour = nearest_neighbor_tour(instance, verbose=verbose)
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
            if verbose:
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

    return tour


def solve_packing_local_search(instance, tour, collected_items_list, algo_type='ttp', Kw=None, max_time_sec=60, verbose=False):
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
            if verbose:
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
    if verbose:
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
    
    if verbose:
        print(f"\nScore {objective.upper()} (brute force): {best_score:.2f}     ")
    return best_tour, best_items


def solve_kctsp_pulp(instance, Kw=1.0, time_limit=60, solver='CBC', verbose=True):
    """ Résolution KCTSP par flots (Flow Formulation) """
    if verbose: print(f"\n--- Lancement PLNE (KCTSP) ---")
    
    prob = pulp.LpProblem("KCTSP_Problem", pulp.LpMaximize)
    n = instance.dimension
    cities = list(range(n))
    
    # --- VARIABLES ---
    # x[i][j] : 1 si arc (i,j) utilisé
    x = pulp.LpVariable.dicts("x", (cities, cities), cat='Binary')
    
    # f[i][j] : Poids transporté sur l'arc (i,j)
    f = pulp.LpVariable.dicts("f", (cities, cities), lowBound=0, upBound=instance.capacity, cat='Continuous')

    # u[i] : Potentiel pour élimination sous-tours (MTZ)
    u = pulp.LpVariable.dicts("u", cities, lowBound=0, upBound=n, cat='Continuous')

    # y[(i,k)] : 1 si item k de la ville i est collecté
    y = {}
    item_map = {} 
    for i in cities:
        if i in instance.items:
            for k_idx, item in enumerate(instance.items[i]):
                y[(i, k_idx)] = pulp.LpVariable(f"y_{i}_{k_idx}", cat='Binary')
                item_map[(i, k_idx)] = item

    # --- FONCTION OBJECTIVE ---    
    # Max Z = Sum(Profit) - Kw * Sum(Distance * Flux)
    total_profit = pulp.lpSum([item_map[key]['p'] * val for key, val in y.items()])
    transport_cost = pulp.lpSum([Kw * instance.dist(i, j) * f[i][j] for i in cities for j in cities if i != j])
    
    prob += total_profit - transport_cost

    # --- CONTRAINTES ---

    # 1. TSP : Degré entrant et sortant = 1
    # Sum(x_ij) = 1  et  Sum(x_ji) = 1
    for i in cities:
        prob += pulp.lpSum([x[i][j] for j in cities if i != j]) == 1
        prob += pulp.lpSum([x[j][i] for j in cities if i != j]) == 1
        prob += x[i][i] == 0 # Pas de boucle sur soi-même
        prob += f[i][i] == 0

    # 2. MTZ : Élimination des sous-tours
    # u_i - u_j + n * x_ij <= n - 1
    prob += u[0] == 0
    for i in range(1, n):
        for j in range(1, n):
            if i != j:
                prob += u[i] - u[j] + n * x[i][j] <= n - 1

    # 3. Conservation de Flux
    # Sum(f_out) - Sum(f_in) = Poids_collecté_à_i
    for i in range(1, n): 
        weight_picked_at_i = 0
        if i in instance.items:
            weight_picked_at_i = pulp.lpSum([item_map[(i, k)]['w'] * y[(i, k)] for k in range(len(instance.items[i])) if (i, k) in y])
        
        flow_out = pulp.lpSum([f[i][j] for j in cities if i != j])
        flow_in  = pulp.lpSum([f[j][i] for j in cities if i != j])
        
        prob += flow_out - flow_in == weight_picked_at_i

    # 4. Départ à vide (Dépôt)
    # f_0j = 0
    for j in range(1, n):
        prob += f[0][j] == 0

    # 5. Capacité sur l'arc
    # f_ij <= C * x_ij
    for i in cities:
        for j in cities:
            if i != j:
                prob += f[i][j] <= instance.capacity * x[i][j]

    # 6. Capacité Globale (redondante mais probablement mieux pour le solveur)
    # Sum(w_ik * y_ik) <= C
    total_weight_picked = pulp.lpSum([item_map[key]['w'] * val for key, val in y.items()])
    prob += total_weight_picked <= instance.capacity

    # --- RESOLUTION ---
    if solver == 'GUROBI':
        solver_engine = pulp.GUROBI(msg=verbose, timeLimit=time_limit)
    elif solver == 'CPLEX':
        solver_engine = pulp.CPLEX_CMD(msg=verbose, timeLimit=time_limit)
    else:
        solver_engine = pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit)
    
    prob.solve(solver_engine)
    
    status = pulp.LpStatus[prob.status]
    if verbose: print(f"Status PLNE: {status}")
    
    if status == 'Optimal':
        # Reconstruction du tour
        tour = [0]
        current = 0
        visited = {0}
        while len(tour) < n:
            found_next = False
            for j in cities:
                if j not in visited and pulp.value(x[current][j]) > 0.9:
                    tour.append(j)
                    visited.add(j)
                    current = j
                    found_next = True
                    break
            if not found_next: break
            
        # Reconstruction des objets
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
def solve_with_sa(instance, initial_tour=None, initial_items=None, iterations=5000, T_start=100.0, T_end=0.001, verbose=True, algo_type='ttp', Kw=0.0001):
    """ Simulated Annealing pour TTP (tour + packing) """
    if verbose: print(f"\n--- Lancement Simulated Annealing ({algo_type.upper()}) sur {instance.dimension} villes ---")
    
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
            if current_w + it['w'] <= instance.capacity * 0.75: # 75% capacity to leave room for SA changes
                collected_set.add(it['id'])
                current_w += it['w']
    else:
        collected_set = set(initial_items)
            
    score = instance.evaluate_kctsp(tour, collected_set, Kw) if algo_type == 'kctsp' else instance.evaluate_ttp(tour, collected_set)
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
        random_modification = random.random()
        if random_modification < 0.5: # 2-opt
            idx1, idx2 = random.sample(range(1, n), 2) # La ville 0 reste fixe
            new_tour[idx1], new_tour[idx2] = new_tour[idx2], new_tour[idx1]
        
        if random_modification >= 0.5 and all_items: # flip item
            item_to_flip = random.choice(all_items)
            
            if item_to_flip['id'] in new_collected:
                new_collected.remove(item_to_flip['id'])
            else:
                # (calcul du poids actuel peut être optimisé en calculant le changement)
                current_total_weight = sum(it['w'] for it in all_items if it['id'] in new_collected)
                if current_total_weight + item_to_flip['w'] <= instance.capacity:
                    new_collected.add(item_to_flip['id'])

        new_score = instance.evaluate_kctsp(new_tour, new_collected, Kw) if algo_type == 'kctsp' else instance.evaluate_ttp(new_tour, new_collected)
        if new_score > score or random.random() < math.exp((new_score - score) / T):
            tour = new_tour
            collected_set = new_collected
            score = new_score
            if score > best_score:
                best_score = score
                best_tour = list(tour)
                best_collected = set(collected_set)
    if verbose:
        print()
    return best_tour, best_collected