import math
import random
from ttp_instance import TTPInstance
import itertools
import pulp
import time


# ---=== TOUR ===---

def tour_random(instance):
    """ Random Tour """
    tour = list(range(instance.dimension))
    cities_to_shuffle = tour[1:]
    random.shuffle(cities_to_shuffle)
    tour[1:] = cities_to_shuffle
    return tour


def tour_nearest_neighbor(instance, verbose=False):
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


def tour_all_nearest_neighbor(instance, start_city=0, verbose=False):
    """ Nearest Neighbor Heuristic from all possible start cities. Returns the best tour found. O(N^3) """
    n = instance.dimension
    best_tour = None
    best_dist = float('inf')
    
    for start in range(n):
        if verbose:
            print(f"All NN - Starting at city {start}      \r", end="")
        unvisited = set(range(n))
        unvisited.remove(start)
        tour = [start]
        current_city = start
        
        while unvisited:
            next_city = min(unvisited, key=lambda city: instance.dist(current_city, city))
            tour.append(next_city)
            unvisited.remove(next_city)
            current_city = next_city
        
        dist = instance.tour_dist(tour)
        if dist < best_dist:
            best_dist = dist
            best_tour = tour
            
    return best_tour


def tour_farthest_insertion(instance, verbose=False):
    """ Farthest Insertion Heuristic. O(N^2). """
    n = instance.dimension
    
    tour = [0]
    unvisited = list(range(1, n))
    farthest = max(unvisited, key=lambda c: instance.dist(0, c))
    tour.append(farthest)
    unvisited.remove(farthest)
    
    # Pré-calcul des distances minimales au tour pour chaque ville non visitée
    min_dist_to_tour = {city: min(instance.dist(city, node) for node in tour) for city in unvisited}

    step = 0
    while unvisited:
        step += 1
        if verbose and step % 100 == 0:
            print(f"Insertion: {step}/{n} \r", end="")

        farthest_city = max(unvisited, key=lambda c: min_dist_to_tour[c]) # la ville la plus loin des noeuds du tour
        
        best_cost = float('inf')
        insert_idx = -1
        
        len_tour = len(tour)
        for i in range(len_tour): # trouver la meilleure arête où insérer
            u, v = tour[i], tour[(i + 1) % len_tour]
            cost = instance.dist(u, farthest_city) + instance.dist(farthest_city, v) - instance.dist(u, v)
            if cost < best_cost:
                best_cost = cost
                insert_idx = i + 1
        
        tour.insert(insert_idx, farthest_city)
        unvisited.remove(farthest_city)
        del min_dist_to_tour[farthest_city]
        
        # Màj des distances minimales pour les restants
        for city in unvisited:
            d = instance.dist(city, farthest_city)
            if d < min_dist_to_tour[city]:
                min_dist_to_tour[city] = d

    return tour


def tour_strip(instance):
    """ Trie par 1 coordonnée (X ou Y), divise en sqrt(N) bandes, alterne le sens de parcours. Prend le meilleur des 2 dimensions. O(N log N)."""
    n = instance.dimension
    cities = [{'id': i, 'x': instance.nodes[i][0], 'y': instance.nodes[i][1]} for i in range(n)]
    citiesX = sorted(cities, key=lambda c: c['x'])
    citiesY = sorted(cities, key=lambda c: c['y'])
    num_strips = int(math.sqrt(n))
    if num_strips < 1: num_strips = 1
    chunk_size = math.ceil(n / num_strips) # taille de chaque bande
    tourX = []
    tourY = []
    for i in range(num_strips):
        start = i * chunk_size
        end = start + chunk_size
        stripX = citiesX[start:end]
        stripY = citiesY[start:end]
        if not stripX: break
        # sort l'autre dimension
        if i % 2 == 0: # up
            stripX.sort(key=lambda c: c['y'])
            stripY.sort(key=lambda c: c['x'])
        else: # down
            stripX.sort(key=lambda c: c['y'], reverse=True)
            stripY.sort(key=lambda c: c['x'], reverse=True)
        tourX.extend([c['id'] for c in stripX])
        tourY.extend([c['id'] for c in stripY])
    
    distX, distY = instance.tour_dist(tourX), instance.tour_dist(tourY)
    return tourX if distX < distY else tourY


def tour_z_order(instance):
    """ Sorts based on Z-order curve by interleaving bits of X and Y. O(N log N) """
    # coordinates -> int for bit manipulation
    xs = [p[0] for p in instance.nodes]
    ys = [p[1] for p in instance.nodes]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    def get_morton_code(idx):
        # Norm to 16-bit integer range (0-65535)
        x = instance.nodes[idx][0]
        y = instance.nodes[idx][1]
        ix = int( (x - min_x) / (max_x - min_x + 1e-9) * 65535 )
        iy = int( (y - min_y) / (max_y - min_y + 1e-9) * 65535 )
        
        # 16-bit interleaving
        bx = f"{ix:016b}"
        by = f"{iy:016b}"
        morton_str = ''.join(bx[i] + by[i] for i in range(16))
        return int(morton_str, 2)

    # Generate codes
    cities_with_code = []
    for i in range(instance.dimension):
        cities_with_code.append( (i, get_morton_code(i)) )
    
    cities_with_code.sort(key=lambda x: x[1])
    
    tour = [x[0] for x in cities_with_code]
    
    if 0 in tour:
        idx_0 = tour.index(0)
        tour = tour[idx_0:] + tour[:idx_0]
        
    return tour


def tour_2opt(instance, tour, max_time_sec=60, verbose=False):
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


def tour_brute_force(instance, limit_nodes=None, verbose=False):
    """ Résolution exacte par Brute Force. O(n!). Limite: Environ n=10-11. """
    if verbose:
        print(f"\n--- Lancement Brute Force TSP sur {instance.dimension} villes ---")
    
    if limit_nodes is None:
        n = instance.dimension
    else:
        n = min(limit_nodes, instance.dimension)
    nodes = list(range(n))
    
    other_cities = [i for i in nodes if i != 0]
    best_tour = None
    best_dist = float('inf')
    total_permutations = math.factorial(n - 1)
    checked = 0
    
    if verbose:
        print(f"Total permutations à vérifier: {total_permutations}")
    
    for perm in itertools.permutations(other_cities):
        checked += 1
        if verbose:
            print(f"Brute Force TSP: Vérification {checked}/{total_permutations}      \r", end="")
        
        tour = [0] + list(perm)
        dist = instance.tour_dist(tour)
        
        if dist < best_dist:
            best_dist = dist
            best_tour = tour
            
    if verbose:
        print(f"\nBrute Force TSP Optimal Distance: {best_dist:.2f}")
    
    return best_tour


def tour_held_karp(instance, verbose=False):
    """ Held-Karp Algorithm pour Résolution exacte de tour. O(n^2 * 2^n). Limite: Environ n=20. """
    n = instance.dimension
    toutes_les_villes = set(range(n))
    
    # memo[(ensemble_villes, ville_actuelle)] = (distance_min, ville_parente)
    memo = {}

    # Chemins directs de la ville 0 vers chaque ville i
    for i in range(1, n):
        ensemble_initial = frozenset([0, i])
        memo[(ensemble_initial, i)] = (instance.dist(0, i), 0)

    # Calcul des sous-ensembles
    for taille in range(3, n + 1):
        if verbose:
            print(f"Held-Karp: Analyse des groupes de {taille} villes...\r", end="")
        
        # On génère toutes les combinaisons de villes de taille 'taille' qui contiennent la ville 0
        villes_sans_zero = range(1, n)
        for combinaison in itertools.combinations(villes_sans_zero, taille - 1):
            ensemble_actuel = frozenset(combinaison) | frozenset([0])

            # Pour chaque ville du groupe, on imagine qu'elle est la dernière étape
            for ville_actuelle in combinaison:
                # L'ensemble précédent est le même groupe, sans la ville où on est
                ensemble_precedent = ensemble_actuel - frozenset([ville_actuelle])
                
                options = []
                # On cherche parmi les villes du groupe précédent quelle était la meilleure étape avant
                for ville_precedente in ensemble_precedent:
                    if (ensemble_precedent, ville_precedente) in memo:
                        dist_jusque_la, _ = memo[(ensemble_precedent, ville_precedente)]
                        cout_total = dist_jusque_la + instance.dist(ville_precedente, ville_actuelle)
                        options.append((cout_total, ville_precedente))
                
                if options:
                    memo[(ensemble_actuel, ville_actuelle)] = min(options)

    # On prend l'ensemble de toutes les villes et on cherche le meilleur retour vers 0
    ensemble_complet = frozenset(range(n))
    
    resultats_finaux = []
    for i in range(1, n):
        if (ensemble_complet, i) in memo:
            distance_totale = memo[(ensemble_complet, i)][0] + instance.dist(i, 0)
            resultats_finaux.append((distance_totale, i))
            
    cout_final, derniere_ville = min(resultats_finaux)

    # Reconstruction
    tour = []
    ville_courante = derniere_ville
    ensemble_courant = ensemble_complet
    
    while ville_courante != 0:
        tour.append(ville_courante)
        _, ville_parente = memo[(ensemble_courant, ville_courante)]
        ensemble_courant = ensemble_courant - frozenset([ville_courante])
        ville_courante = ville_parente
    
    tour.append(0)
    tour.reverse()
    
    if verbose:
        print(f"\nDistance optimale : {cout_final:.2f}")

    return tour





# ---=== ITEMS ===---

def items_random(instance):
    """ Retourne une sélection aléatoire d'items """
    collected = set()
    current_weight = 0
    all_items = []
    for node_idx, items in instance.items.items():
        for it in items:
            all_items.append(it)
    random.shuffle(all_items) # Random
    for it in all_items:
        if current_weight + it['w'] <= instance.capacity:
            collected.add(it['id'])
            current_weight += it['w']
    return collected

def items_profit_weight_ratio(instance, verbose=False):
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


def items_dist_profit_weight_ratio(instance, tour):
    """ Conserve le tour donné mais optimise le sac à dos en prenant en compte la distance restante jusqu'à la fin """
    n = len(tour)
    
    dist_to_end = {} # distances du sommet v jusqu'au dépôt en suivant le reste du tour
    current_distance = 0
    
    accumulated_dist = 0
    for i in range(len(tour) - 2, -1, -1): # de la fin vers le début
        u = tour[i]
        v = tour[i+1]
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
            
    return collected


def items_bitflip(instance, tour, collected_items_list, algo_type='ttp', Kw=None, max_time_sec=60, verbose=False):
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
                print(f"Bitflip It {iteration_count}, {time.time() - start_time:.1f}/{max_time_sec}s - Item {i+1}/{len(all_items_refs)} - Best: {best_score:.2f}           \r", end="")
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
                    
    return current_collected


def items_brute_force(instance, tour, limit_items=None, verbose=False, algo_type='ttp', Kw=None):
    """ Essaye toutes les combinaisons d'items pour un tour fixe. O(2^m), m=items """
    if verbose:
        print(f"\n--- Lancement Brute Force Items ({algo_type.upper()}) sur tour fixe de {instance.dimension} villes ---")
    
    if algo_type == 'kctsp':
        if Kw is None: raise ValueError("Kw doit être fourni")
        calc_score = lambda t, c: instance.evaluate_kctsp(t, c, Kw)
    else:
        calc_score = lambda t, c: instance.evaluate_ttp(t, c)

    all_items = []
    for city_idx, items in instance.items.items():
        for item in items:
            all_items.append(item)
    
    if limit_items is not None:
        all_items = all_items[:limit_items]
    
    m = len(all_items)
    n_total_solutions = 2**m
    if verbose: print(f"Total de solutions: {n_total_solutions}")
    
    best_score = -float('inf')
    best_items = None
    
    for item_mask in range(2**m):
        selected_items = set()
        total_weight = 0            
        for i, item in enumerate(all_items):
            if item_mask & (1 << i): # check if bit i is set
                selected_items.add(item['id'])
                total_weight += item['w']
        
        if total_weight > instance.capacity:
            continue
        
        score = calc_score(tour, selected_items)
        if score > best_score:
            best_score = score
            best_items = selected_items.copy()
    
    if verbose: print(f"Score {algo_type.upper()} (brute force items): {best_score:.2f}     ")
    return best_items



#  ---=== SOLVE (TOUR + ITEMS) ===---

def solve_random(instance):
    """ Random Tour + Random Packing """
    tour = tour_random(instance)
    items = items_random(instance)
    return tour, items

def solve_brute_force(instance, limit_nodes=None, verbose=True, objective='ttp', Kw=None):
    """ Essaye toutes les combinaisons de tours et de sélections d'items. O(n! * 2^m), n=villes, m=items """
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



def solve_kctsp_pulp_literature(instance, Kw=1.0, time_limit=60, solver='CBC', verbose=True):
    """
    Résolution KCTSP utilisant la formulation 'Time-Dependent' / Layered Graph.
    
    Références :
    [1] Picard & Queyranne (1978): Formulation sur un graphe étendu en couches (Time-Expanded Graph).
    [2] Abeledo et al. (2010): Analyse polyédrale de la formulation Picard & Queyranne.
    
    Cette formulation utilise des variables x[t][i][j] où 't' est la position dans le tour.
    Pour le KCTSP, nous ajoutons des variables de flux f[t][i][j] indexées par le temps
    pour gérer l'accumulation linéaire du poids.
    """
    if verbose: print(f"\n--- Lancement PLNE (Litterature / Layered Graph) ---")
    
    prob = pulp.LpProblem("KCTSP_Picard_Queyranne", pulp.LpMaximize)
    n = instance.dimension
    cities = list(range(n))
    steps = list(range(n)) # Les étapes (steps) du tour : de 0 à n-1    t=0 : départ du dépôt.     t=n-1 : retour au dépôt.
    
    # --- VARIABLES ---
    
    # 1. Variables de chemin (Picard & Queyranne)
    # x[t][i][j] : 1 si l'arc (i,j) est utilisé à l'étape t
    # (on quitte i à l'étape t pour aller vers j)
    x = pulp.LpVariable.dicts("x", (steps, cities, cities), cat='Binary')
    
    # 2. Variables de Flux indexées par le temps (Adaptation KCTSP)
    # f[t][i][j] : Poids total transporté sur l'arc (i,j) à l'étape t
    f = pulp.LpVariable.dicts("f", (steps, cities, cities), lowBound=0, upBound=instance.capacity, cat='Continuous')

    # 3. Variables de collecte (Items)
    # y[i][k] : 1 si l'item k de la ville i est collecté (Global)
    y = {}
    item_map = {}
    for i in cities:
        if i in instance.items:
            for k_idx, item in enumerate(instance.items[i]):
                y[(i, k_idx)] = pulp.LpVariable(f"y_{i}_{k_idx}", cat='Binary')
                item_map[(i, k_idx)] = item

    # 4. Variables auxiliaires pour lier le poids au temps
    # w_added[t][i] : Poids récupéré à la ville i LORSQU'elle est visitée à l'étape t
    w_added = pulp.LpVariable.dicts("w_added", (steps, cities), lowBound=0, upBound=instance.capacity, cat='Continuous')

    # --- FONCTION OBJECTIVE ---
    # Max Z = Somme(Profits) - Kw * Somme(Distance * Flux_à_l_étape_t)
    
    total_profit = pulp.lpSum([item_map[key]['p'] * val for key, val in y.items()])
    
    # Le coût est calculé explicitement sur chaque couche t
    transport_cost = pulp.lpSum([
        Kw * instance.dist(i, j) * f[t][i][j] 
        for t in steps 
        for i in cities 
        for j in cities if i != j
    ])
    
    prob += total_profit - transport_cost

    # --- CONTRAINTES ---

    # 1. Contraintes de Graphe en Couches (Picard & Queyranne structure)
    
    # Départ du dépôt à t=0
    # On doit quitter le nœud 0 vers un nœud j à l'étape 0
    prob += pulp.lpSum([x[0][0][j] for j in cities if j != 0]) == 1
    
    # Retour au dépôt à la fin (t=n-1)
    # On doit arriver au nœud 0 depuis un nœud i à la dernière étape
    prob += pulp.lpSum([x[n-1][i][0] for i in cities if i != 0]) == 1

    # Conservation du flux du véhicule (Chemin Hamiltonien)
    # Si on arrive à j à l'étape t-1, on doit repartir de j à l'étape t
    for t in range(1, n):
        for j in cities:
            # Flux entrant à t-1 (somme des x[t-1][i][j]) == Flux sortant à t (somme des x[t][j][k])
            flow_in_vehicle = pulp.lpSum([x[t-1][i][j] for i in cities if i != j])
            flow_out_vehicle = pulp.lpSum([x[t][j][k] for k in cities if k != j])
            prob += flow_in_vehicle == flow_out_vehicle

    # Visite unique (sauf dépôt géré par start/end)
    # Chaque ville i (sauf 0) doit être quittée exactement une fois sur l'ensemble des étapes
    for i in range(1, n):
        prob += pulp.lpSum([x[t][i][j] for t in range(n) for j in cities if j != i]) == 1

    # Interdiction des boucles immédiates et arcs invalides
    for t in steps:
        for i in cities:
            prob += x[t][i][i] == 0 # Pas de boucle sur soi-même
            prob += f[t][i][i] == 0

    # 2. Gestion du Poids (Flow Formulation sur Layered Graph)
    
    # Capacité sur l'arc : f_ijt <= C * x_ijt
    for t in steps:
        for i in cities:
            for j in cities:
                if i != j:
                    prob += f[t][i][j] <= instance.capacity * x[t][i][j]

    # Conservation du flux de poids
    # Poids sortant de i à l'étape t = Poids entrant dans i à l'étape t-1 + Poids ajouté à i (si visité à t)
    
    # Pour t=0 (Départ dépôt) : Le véhicule part vide.
    for j in cities:
        if j != 0:
            prob += f[0][0][j] == 0

    # Pour t > 0 :
    for t in range(1, n): # Étapes 1 à n-1
        for i in cities:
            # Poids qui part de i vers n'importe quel j à l'étape t
            weight_leaving_i = pulp.lpSum([f[t][i][j] for j in cities if i != j])
            
            # Poids qui est arrivé à i depuis n'importe quel k à l'étape précédente
            weight_arriving_i = pulp.lpSum([f[t-1][k][i] for k in cities if k != i])
            
            # Conservation : Ce qui part = Ce qui arrive + Ce qu'on ramasse ici
            prob += weight_leaving_i == weight_arriving_i + w_added[t][i]

    # 3. Liaison Collecte (Items) <-> Temps (Couches)
    
    # Le poids ajouté w_added[t][i] ne peut être > 0 que si on visite i à l'étape t
    # w_added[t][i] <= Capacity * (somme des arcs sortant de i à t)
    for t in range(n):
        for i in cities:
            is_visited_at_t = pulp.lpSum([x[t][i][j] for j in cities if j != i])
            prob += w_added[t][i] <= instance.capacity * is_visited_at_t

    # La somme des poids ajoutés sur toutes les étapes pour la ville i doit être égale
    # au poids des objets qu'on a décidé de collecter (variable y)
    for i in cities:
        if i in instance.items:
            weight_of_selected_items = pulp.lpSum([item_map[(i, k)]['w'] * y[(i, k)] for k in range(len(instance.items[i])) if (i, k) in y])
            # Somme sur t de w_added[t][i]
            prob += pulp.lpSum([w_added[t][i] for t in steps]) == weight_of_selected_items
        else:
            prob += pulp.lpSum([w_added[t][i] for t in steps]) == 0

    # 4. Capacité Globale
    total_weight_picked = pulp.lpSum([item_map[key]['w'] * val for key, val in y.items()])
    prob += total_weight_picked <= instance.capacity

    # --- RESOLUTION ---
    if solver == 'GUROBI': # plus rapide
        solver_engine = pulp.GUROBI(msg=verbose, timeLimit=time_limit)
    elif solver == 'CPLEX':
        solver_engine = pulp.CPLEX_CMD(msg=verbose, timeLimit=time_limit)
    else:
        solver_engine = pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit)
    
    prob.solve(solver_engine)
    
    status = pulp.LpStatus[prob.status]
    if verbose: print(f"Status PLNE (Litterature): {status}")
    
    if status == 'Optimal' or status == 'Feasible':
        # Reconstruction du tour basée sur le temps t
        # On cherche x[0][0][j] == 1, puis x[1][j][k] == 1, etc.
        tour = [0] * n
        current_node = 0
        tour[0] = 0
        
        for t in range(n - 1): # De 0 à n-2
            found = False
            for j in cities:
                if j != current_node and pulp.value(x[t][current_node][j]) > 0.9:
                    tour[t+1] = j
                    current_node = j
                    found = True
                    break
            if not found:
                if verbose: print(f"Erreur reconstruction tour à l'étape {t}")
                break
        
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

# Simulated Annealing
def solve_sa(instance, initial_tour, initial_items=None, iterations=None, max_time_sec=10, T_start=50.0, T_end=0.005, verbose=True, algo_type='ttp', Kw=0.0001):
    """ 
    Simulated Annealing pour TTP (tour + packing)
    
    Args:
        iterations: Fixed number of iterations (old)
        max_time_sec: Time budget in seconds (overrides iterations)
    """
    if verbose: print(f"\n--- Lancement Simulated Annealing ({algo_type.upper()}) sur {instance.dimension} villes ---")
    
    # mode
    time_based = max_time_sec is not None
    if not time_based and iterations is None:
        raise ValueError("Must provide either 'iterations' or 'max_time_sec'")
    
    n = instance.dimension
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
    
    start_time = time.time()
    iteration = 0
    
    # Estimating iteration count
    if time_based:
        calibration_start = time.time()
        for _ in range(2): # 2 calibration iterations
            new_tour = list(tour)
            new_collected = set(collected_set)
            idx1, idx2 = sorted(random.sample(range(1, n), 2))
            new_tour[idx1:idx2+1] = reversed(new_tour[idx1:idx2+1])
            if all_items:
                item_to_flip = random.choice(all_items)
                current_total_weight = sum(it['w'] for it in all_items if it['id'] in new_collected)
                if item_to_flip['id'] not in new_collected and current_total_weight + item_to_flip['w'] <= instance.capacity:
                    new_collected.add(item_to_flip['id'])
            new_score = instance.evaluate_kctsp(new_tour, new_collected, Kw) if algo_type == 'kctsp' else instance.evaluate_ttp(new_tour, new_collected)
        
        calibration_time = time.time() - calibration_start
        avg_iter_time = calibration_time / 2
        # based on remaining time after calibration
        remaining_time = max_time_sec - calibration_time
        estimated_iterations = int(remaining_time / avg_iter_time)
        estimated_iterations = max(1, estimated_iterations) # > 1 iteration
        
        if verbose: 
            print(f"(Score Initial: {score:.2f}, Time budget: {max_time_sec:.2f}s, Estimated iterations: {estimated_iterations}, Avg iter time: {avg_iter_time*1000:.2f}ms)")
    else:
        estimated_iterations = iterations
        if verbose: 
            print(f"(Score Initial: {score:.2f}, T schedule: {T_start} -> {T_end}, {iterations} iterations)")
    
    # Main SA loop
    while True:
        if time_based:
            elapsed = time.time() - start_time
            if elapsed >= max_time_sec:
                break
            progress = elapsed / max_time_sec
        else:
            if iteration >= iterations:
                break
            progress = iteration / iterations
        
        T = T_start * (T_end / T_start) ** progress
        
        if verbose and iteration % max(1, estimated_iterations // 20) == 0: # Prints 20 times
            if time_based:
                print(f"It {iteration} - {elapsed:.2f}/{max_time_sec:.2f}s - T={T:.4f} - Current: {score:.2f} - Best: {best_score:.2f}      \r", end="")
            else:
                print(f"It {iteration+1}/{iterations} - T={T:.4f} - Current Score: {score:.2f} - Best Score: {best_score:.2f}      \r", end="")

        new_tour = list(tour)
        new_collected = set(collected_set)
        random_modification = random.random()
        if random_modification < 0.5: # 2-opt
            idx1, idx2 = sorted(random.sample(range(1, n), 2))
            new_tour[idx1:idx2+1] = reversed(new_tour[idx1:idx2+1])
        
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
        
        iteration += 1
    
    if verbose:
        if time_based:
            print(f"\nCompleted {iteration} iterations in {time.time() - start_time:.2f}s")
        else:
            print()
    
    return best_tour, best_collected