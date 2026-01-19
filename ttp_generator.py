import math
import random
import os

class TTPGenerator:
    def __init__(self):
        pass

    @staticmethod
    def generate_file(filename, n_cities, n_items, max_items_per_city, capacity_factor=0.5, min_speed=0.1, max_speed=1.0, renting_ratio=1.5, grid_size=None, mode='fancy'):
        """ Génère un fichier .ttp valide avec les contraintes spécifiées """
        
        # on ne peut pas mettre d'items dans la ville 1 (index 0)
        available_slots = (n_cities - 1) * max_items_per_city
        if n_items > available_slots:
            raise ValueError(f"Impossible de placer {n_items} items dans {n_cities-1} villes avec un max de {max_items_per_city} par ville (Max possible: {available_slots})")

        # Génération des coordonées: on adapte la taille de la grille au nombre de villes
        if grid_size is None:
            grid_size = n_cities * 10 
        
        if mode == 'fancy': # plus uniforme
            coords = set()
            grid_cells = int(math.sqrt(n_cities) * 1.3) # nb cellules par dimension
            # print(f"Using fancy mode for city distribution: {grid_cells}x{grid_cells} grid")
            cell_size = grid_size / grid_cells
            
            all_cells = [(i, j) for i in range(grid_cells) for j in range(grid_cells)]
            random.shuffle(all_cells)
            
            for idx in range(n_cities):
                if idx >= len(all_cells):
                    while True:
                        x = random.randint(0, grid_size)
                        y = random.randint(0, grid_size)
                        if (x, y) not in coords:
                            coords.add((x, y))
                            break
                    continue
                
                cell_x, cell_y = all_cells[idx]
                
                base_x = int(cell_x * cell_size + cell_size / 2)
                base_y = int(cell_y * cell_size + cell_size / 2)
                perturb_x = random.randint(-int(cell_size * 0.2), int(cell_size * 0.2))
                perturb_y = random.randint(-int(cell_size * 0.2), int(cell_size * 0.2))
                x = base_x + perturb_x
                y = base_y + perturb_y
                
                x = max(0, min(grid_size, x))
                y = max(0, min(grid_size, y))
                coords.add((x, y))
        else: # random simple
            coords = set()
            while len(coords) < n_cities:
                x = random.randint(0, grid_size)
                y = random.randint(0, grid_size)
                coords.add((x, y))
        
        nodes = list(coords)

        # Génération des Items
        items = []
        city_counts = {i: 0 for i in range(1, n_cities)} # 1 à n-1 (on saute 0)
        eligible_cities = list(range(1, n_cities))
        
        # scale_factor = max(1.0, grid_size / 200.0) # item: linear scale avec grid size
        scale_factor = grid_size / 100.0 # item: linear scale avec grid size
        total_weight = 0
        
        for k in range(1, n_items + 1):
            if not eligible_cities:
                break
                
            city_idx = random.choice(eligible_cities)
            
            weight = random.randint(1, 100)
            noise = random.uniform(0.8, 1.2)
            base_profit = int(weight * 10 * noise * scale_factor)
            profit = base_profit + random.randint(0, int(50 * scale_factor))
            
            items.append((k, profit, weight, city_idx + 1))
            
            total_weight += weight
            city_counts[city_idx] += 1
            
            if city_counts[city_idx] >= max_items_per_city: # ville pleine
                eligible_cities.remove(city_idx)

        capacity = math.ceil(total_weight * capacity_factor)

        with open(filename, 'w') as f:
            f.write(f"PROBLEM NAME: generated_{n_cities}_{n_items}\n")
            f.write("KNAPSACK DATA TYPE: bounded strongly corr\n")
            f.write(f"DIMENSION: {n_cities}\n")
            f.write(f"NUMBER OF ITEMS: {n_items}\n")
            f.write(f"CAPACITY OF KNAPSACK: {capacity}\n")
            f.write(f"MIN SPEED: {min_speed}\n")
            f.write(f"MAX SPEED: {max_speed}\n")
            f.write(f"RENTING RATIO: {renting_ratio}\n")
            f.write("EDGE_WEIGHT_TYPE: CEIL_2D\n")
            
            f.write("NODE_COORD_SECTION\t(INDEX, X, Y)\n")
            for i, (x, y) in enumerate(nodes):
                f.write(f"{i+1}\t{int(x)}\t{int(y)}\n")
            
            f.write("ITEMS SECTION\t(INDEX, PROFIT, WEIGHT, ASSIGNED NODE NUMBER)\n")
            for item in items:
                f.write(f"{item[0]}\t{item[1]}\t{item[2]}\t{item[3]}\n")

        return filename
    @staticmethod
    def create_random(n_cities=30, n_items=30, max_items_per_city=2, mode="fancy", **kwargs):
        """ Crée une instance TTP aléatoire et la sauvegarde dans un fichier .ttp """
        from ttp_instance import TTPInstance
        filename = f"generated_{n_cities}_{n_items}.ttp"
        TTPGenerator.generate_file(filename, n_cities, n_items, max_items_per_city, mode=mode, **kwargs)
        print(f"Instance générée sauvegardée sous : {filename}")
        return TTPInstance(filename)
