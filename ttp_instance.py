import math
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import time
import json


class TTPInstance:
    def __init__(self, filepath):
        self.nodes = [] # (x, y)
        self.items = {} # node_index -> dicts list {'id', 'p', 'w'}
        self.capacity = 0
        self.dimension = 0
        self.min_speed = 0.1
        self.max_speed = 1.0
        self.renting_ratio = 1.0
        self.name = ""
        self.load(filepath) if filepath else None
    

    def load(self, filepath):
        """ Charge une instance TTP depuis un fichier .ttp """
        with open(filepath, 'r') as f:
            lines = f.readlines()
        section = "HEADER"
        for line in lines:
            line = line.strip()
            if not line: continue
            if "NODE_COORD_SECTION" in line: section = "NODES"; continue
            if "ITEMS SECTION" in line: section = "ITEMS"; continue
            
            if section == "HEADER":
                if "PROBLEM NAME" in line: self.name = line.split(":")[1].strip()
                if "CAPACITY OF KNAPSACK" in line: self.capacity = int(line.split(":")[1].strip())
                if "DIMENSION" in line: self.dimension = int(line.split(":")[1].strip())
                if "MIN SPEED" in line: self.min_speed = float(line.split(":")[1].strip())
                if "MAX SPEED" in line: self.max_speed = float(line.split(":")[1].strip())
                if "RENTING RATIO" in line: self.renting_ratio = float(line.split(":")[1].strip())

            elif section == "NODES":
                parts = line.split()
                self.nodes.append((float(parts[1]), float(parts[2])))

            elif section == "ITEMS":
                parts = line.split()
                item_idx, p, w, node_idx = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]) - 1
                if node_idx not in self.items: self.items[node_idx] = []
                self.items[node_idx].append({'id': item_idx, 'p': p, 'w': w})
    

    def dist(self, i, j):
        """ Distance Euclidienne """
        n1, n2 = self.nodes[i], self.nodes[j]
        return math.sqrt((n1[0]-n2[0])**2 + (n1[1]-n2[1])**2)
    
    def tour_dist(self, tour):
        """ Calculate total distance of a tour """
        total_dist = 0.0
        n = len(tour)
        for i in range(n):
            total_dist += self.dist(tour[i], tour[(i + 1) % n])
        return total_dist
    
    
    def evaluate_kctsp(instance, tour, collected_items_set, Kw):
        """ Fonction objective LINÉAIRE (KCTSP). Coût = Kw * distance * poids_porté_sur_l_arete """
        current_profit = 0
        current_weight = 0
        total_transport_cost = 0.0
        
        # 1. Calcul du profit et prépa des objets
        picked_per_city = {i: [] for i in tour}
        for city_idx, items in instance.items.items():
            for item in items:
                if item['id'] in collected_items_set:
                    picked_per_city[city_idx].append(item)
                    current_profit += item['p']

        # 2. Parcours du tour pour calculer le coût de transport pondéré
        n = len(tour)
        for i in range(n):
            u = tour[i]
            v = tour[(i+1) % n]
            
            # On ajoute le poids des objets pris à la ville u AVANT de partir
            for item in picked_per_city[u]:
                current_weight += item['w']
            
            if current_weight > instance.capacity:
                return -float('inf')
                
            dist = instance.dist(u, v)
            
            # Coût KCTSP : Distance * Poids * Coût_Unitaire
            cost_segment = dist * current_weight * Kw
            total_transport_cost += cost_segment
            
        return current_profit - total_transport_cost

    def evaluate_ttp(self, tour, collected_items_set):
        """ Fonction objective NON-LINÉAIRE (TTP). Coût = temps de parcours * renting_ratio """
        total_dist = 0.0
        total_time = 0.0
        current_weight = 0.0
        current_profit = 0.0
        
        speed_drop = (self.max_speed - self.min_speed) / self.capacity
        n = len(tour)
        
        for i in range(n):
            u = tour[i]
            next_city_index = (i + 1) % n
            v = tour[next_city_index]
            
            # Collecte des objets à la ville courante u
            if u in self.items:
                for item in self.items[u]:
                    if item['id'] in collected_items_set:
                        current_weight += item['w']
                        current_profit += item['p']
            
            if current_weight > self.capacity:
                return -float('inf') 
            
            current_speed = self.max_speed - (current_weight * speed_drop)
            
            if current_speed < self.min_speed:
                current_speed = self.min_speed
                
            dist = self.dist(u, v)
            total_time += dist / current_speed
            
        # Fonction Objective: Profit total - Coût
        return current_profit - (total_time * self.renting_ratio)
    

    def save_solution(self, filepath, tour=None, items=None):
        """ Sauvegarde le tour et/ou les items dans un fichier JSON. Les items (set) sont convertis en liste pour le JSON """
        data = {}

        data['tour'] = tour if tour is not None else None
        data['items'] = list(items) if items is not None else None
            
        print(filepath, type(filepath))
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Solution sauvegardée dans : {filepath}")


    def load_solution(self, filepath):
        """ Charge une solution depuis un fichier JSON. Retourne (tour, items_set). Les items sont reconvertis en set """
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        tour = data.get('tour') # Sera None si null dans le JSON
        items_list = data.get('items')
        
        # Reconversion list -> set
        items_set = set(items_list) if items_list is not None else None
        
        print(f"Solution chargée depuis : {filepath}")
        return tour, items_set
        

    def plot_solution(self, tour, collected_items, title, sub_nodes_count=None, base_height=12, full_detail=False, objective='ttp', Kw=1.0, show=True, verbose=False):
        """ Affiche la solution avec les paramètres demandés """
        if verbose: print("Preparing plot...")
        limit = min(sub_nodes_count, len(self.nodes)) if sub_nodes_count else len(self.nodes)
        visible_nodes_indices = range(limit)
        
        X = [self.nodes[i][0] for i in visible_nodes_indices]
        Y = [self.nodes[i][1] for i in visible_nodes_indices]
        
        x_range = max(X) - min(X) if len(X) > 1 else 1.0
        y_range = max(Y) - min(Y) if len(Y) > 1 else 1.0
        coord_scale = max(x_range, y_range)
        
        data_aspect = x_range / y_range if y_range > 0 else 1.0
        if full_detail: base_height *= 3
        fig_width = base_height * data_aspect + 1.5 # 1.5: colorbar margin
        fig_height = base_height
        
        fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=50)
        
        node_label_offset = (coord_scale * 0.07) / base_height # node number
        item_base_offset = (coord_scale * 0.06) / base_height # first item
        item_spacing = (coord_scale * 0.06) / base_height # between items

        def fmt(val):
            return f"{int(val)}" if isinstance(val, (int, float)) and val == int(val) else f"{val:.2f}"
        
        if tour: # Tour
            tour_x = [self.nodes[i][0] for i in tour] + [self.nodes[tour[0]][0]]
            tour_y = [self.nodes[i][1] for i in tour] + [self.nodes[tour[0]][1]]
            ax.plot(tour_x, tour_y, c='gray', linestyle='-', linewidth=1, alpha=0.5, zorder=1)
            
            # coûts par segment
            collected_set = set(collected_items) if collected_items else set()
            picked_per_city = {i: [] for i in tour}
            for i in tour:
                if i in self.items:
                    for item in self.items[i]:
                        if item['id'] in collected_set:
                            picked_per_city[i].append(item)
            
            speed_drop = (self.max_speed - self.min_speed) / self.capacity
            acc_weight = 0
            
            # Flèches avec coût
            for k in range(len(tour)):
                u = tour[k]
                v = tour[(k+1)%len(tour)]
                
                for item in picked_per_city[u]:
                    acc_weight += item['w']
                
                speed = self.max_speed - (acc_weight * speed_drop)
                if speed < self.min_speed:
                    speed = self.min_speed
                
                dist = self.dist(u, v)
                time_cost = dist / speed
                
                start = (self.nodes[u][0], self.nodes[u][1])
                end = (self.nodes[v][0], self.nodes[v][1])
                
                ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->, head_width=0.4, head_length=0.8", color='gray', lw=1.5))


                mid_x = (start[0] + end[0]) / 2
                mid_y = (start[1] + end[1]) / 2
                
                if limit <= 10 or full_detail: # detailed
                    if objective == 'kctsp':
                        label = f"d:{fmt(dist)}\nw:{acc_weight}\nct:{fmt(dist * acc_weight * Kw)}"
                    else:  # 'ttp'
                        label = f"d:{fmt(dist)}\nw:{acc_weight}\nv:{speed:.2f}\nt:{time_cost:.1f}"
                    fontsize = 8
                elif limit <= 30: # medium
                    if objective == 'kctsp':
                        label = f"{fmt(dist)}|{acc_weight}|{fmt(dist * acc_weight * Kw)}"
                    else:  # 'ttp'
                        label = f"{fmt(dist)}|{acc_weight}|{time_cost:.1f}"
                    fontsize = 7
                else: # minimal
                    label = f"{fmt(dist)}"
                    fontsize = 6
                
                ax.text(mid_x, mid_y, label, fontsize=fontsize, ha='center', bbox=dict(boxstyle='round, pad=0.3', facecolor='white', alpha=0.7, edgecolor='gray'), zorder=5)
        
        if verbose: print("Plotting nodes...")
        # Villes
        ax.scatter(X, Y, c='cornflowerblue', s=120, edgecolors='k', zorder=2)
        ax.scatter(X[0], Y[0], c='red', marker='s', s=180, edgecolors='k', zorder=3, label='Dépôt') # Dépôt
        for i in visible_nodes_indices:
            ax.text(X[i], Y[i] + node_label_offset, str(i+1), fontsize=10, ha='center', color='navy', fontweight='bold')
        

        # Items (mapping couleur/taille) - VECTORIZED
        if verbose: print("Plotting items...")
        collected_set = set(collected_items) if collected_items else set()
        all_p = [it['p'] for n_idx, it_list in self.items.items() for it in it_list if n_idx < limit]
        all_w = [it['w'] for n_idx, it_list in self.items.items() for it in it_list if n_idx < limit]
        
        if all_p:
            norm = mcolors.Normalize(vmin=min(all_p), vmax=max(all_p))
            cmap = plt.cm.viridis
            min_w = min(all_w)
            max_w = max(all_w)
            w_range = max_w - min_w if max_w > min_w else 1

            # Batch item pour optimisation
            taken_px, taken_py, taken_colors, taken_sizes = [], [], [], []
            not_taken_px, not_taken_py, not_taken_colors, not_taken_sizes = [], [], [], []
            
            for i in visible_nodes_indices:
                if i in self.items:
                    for k, item in enumerate(self.items[i]):
                        color = cmap(norm(item['p'])) # couleur selon profit
                        # Map weight from [min_w, max_w] to [30, 200]
                        size = 30 + ((item['w'] - min_w) / w_range) * 170
                        
                        px = self.nodes[i][0] + item_base_offset + (k * item_spacing)
                        py = self.nodes[i][1] - item_base_offset - (k * item_spacing)
                        
                        is_taken = item['id'] in collected_set
                        
                        if is_taken:
                            taken_px.append(px)
                            taken_py.append(py)
                            taken_colors.append(color)
                            taken_sizes.append(size)
                        else:
                            not_taken_px.append(px)
                            not_taken_py.append(py)
                            not_taken_colors.append(color)
                            not_taken_sizes.append(size)
            
            if not_taken_px:
                ax.scatter(not_taken_px, not_taken_py, c=not_taken_colors, s=not_taken_sizes, edgecolors='none', linewidths=0, alpha=0.4, zorder=4)
            if taken_px:
                ax.scatter(taken_px, taken_py, c=taken_colors, s=taken_sizes, edgecolors='red', linewidths=1, alpha=1.0, zorder=4)
    
        if verbose: print("Adding legends and titles...")

        # Légende et Titre
        coll_set = set(collected_items) if collected_items else set()
        if objective == 'kctsp':
            real_score = self.evaluate_kctsp(tour, coll_set, Kw=Kw)
        else:  # 'ttp'
            real_score = self.evaluate_ttp(tour, coll_set)
        total_profit = sum([it['p'] for node in self.items.values() for it in node if it['id'] in coll_set])
        cost = total_profit - real_score
        if objective == 'kctsp':
            objective_name = "KCTSP"
        else:
            objective_name = "TTP"
        # title_text = (
        #     f"{title}\n"
        #     f"Villes: {limit} | Items: {len(coll_set)}/{len(all_p)}\n"
        #     f"Profit Brut: {total_profit:.0f}  -  Coût Temps: {cost:.0f}\n"
        #     f"SCORE FINAL: {real_score:.2f}"
        # )
        title_text = f"{title} | {objective_name} Solution | Villes: {limit} | Items: {len(coll_set)}/{len(all_p)} | SCORE FINAL: {real_score:.2f}"
        ax.set_title(title_text, fontsize=14, fontweight='bold')

        if verbose: print("Calculating detailed formula...")
        
        total_time = 0.0
        total_dist = 0.0
        min_speed_observed = self.max_speed
        max_weight_carried = 0
        picked_per_city_calc = {i: [] for i in tour}
        for i in tour:
            if i in self.items:
                for item in self.items[i]:
                    if item['id'] in coll_set:
                        picked_per_city_calc[i].append(item)
        
        speed_drop = (self.max_speed - self.min_speed) / self.capacity
        acc_weight_calc = 0
        
        for k in range(len(tour)):
            u = tour[k]
            v = tour[(k+1)%len(tour)]
            
            for item in picked_per_city_calc[u]:
                acc_weight_calc += item['w']
            
            max_weight_carried = max(max_weight_carried, acc_weight_calc)
            
            speed_calc = self.max_speed - (acc_weight_calc * speed_drop)
            if speed_calc < self.min_speed:
                speed_calc = self.min_speed
            
            min_speed_observed = min(min_speed_observed, speed_calc)
            
            d = self.dist(u, v)
            total_dist += d
            total_time += d / speed_calc
        
        if objective == 'kctsp':
            total_weight_cost = 0
            for k in range(len(tour)):
                u = tour[k]
                v = tour[(k+1)%len(tour)]
                d = self.dist(u, v)
                weight_on_arc = sum(item['w'] for city in tour[:k+1] if city in self.items for item in self.items[city] if item['id'] in coll_set)
                total_weight_cost += Kw * d * weight_on_arc
            
            formula_text = (
                "KCTSP Model:\n"
                f"- Capacité Max: {int(self.capacity)} | Poids Max Porté: {int(max_weight_carried)}\n"
                f"- Coût par Kg-Km: {Kw}\n"
                f"- Distance Totale: {fmt(total_dist)}\n"
                f"- Coût Transport: Σ(distance × poids × {Kw}) = {fmt(total_weight_cost)}\n"
                f"- SCORE = {int(total_profit)} (profits) - {fmt(total_weight_cost)} (coût) = {fmt(real_score)}"
            )
        else: # 'ttp'
            formula_text = (
                "TTP Model:\n"
                f"- Capacité Max: {int(self.capacity)} | Poids Max Porté: {int(max_weight_carried)}\n"
                f"- Vitesse: v(w) = {fmt(self.max_speed)} - w×{speed_drop:.4f}\n"
                f"  -> Vitesse Min Atteinte: {fmt(min_speed_observed)} (limite: {fmt(self.min_speed)})\n"
                f"- Distance Totale: {fmt(total_dist)}\n"
                f"- Temps Total: {fmt(total_time)} unités\n"
                f"- Coût Temps: {fmt(total_time)} × {fmt(self.renting_ratio)} = {fmt(total_time * self.renting_ratio)}\n"
                f"- SCORE = {int(total_profit)} (profits) - {fmt(cost)} (coût) = {fmt(real_score)}"
            )
        ax.text(0.07, 0.72, formula_text, transform=ax.transAxes, fontsize=9, verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.8', facecolor='lightyellow', alpha=0.5, edgecolor='gray'), family='monospace', zorder=10)

        if verbose: print("Finalizing plot...")
        
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.01)
        cbar.set_label('Item Profit')
        margin = coord_scale * 0.05
        ax.set_xlim(min(X) - margin, max(X) + margin)
        ax.set_ylim(min(Y) - margin, max(Y) + margin)
        
        plt.tight_layout(pad=0.5)
        if verbose: print("Saving plot...")
        plt.savefig(f"{self.name}_solution_plot.png", dpi=100)
        if verbose: print("Showing plot...")
        if show:
            plt.show()

    
    def __str__(self):
        return f"TTPInstance(name={self.name}, dimension={self.dimension}, capacity={self.capacity}, renting_ratio={self.renting_ratio})"