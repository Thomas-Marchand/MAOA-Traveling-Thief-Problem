# Projet MAOA : Traveling Thief Problem (TTP) et variantes

---

## Exécution du code
Le code est organisé dans plusieurs fichiers Python. Le fichier principal pour exécuter les algorithmes est `main.py`. Vous pouvez exécuter ce fichier en ligne de commande. `pulp` est requis. Pour effectuer un benchmark des algorithmes, utilisez `compare_algos.py`.

## Algorithmes implémentés
Nous avons implémenté plusieurs algorithmes pour résoudre le TTP et ses variantes :
### Heuristiques (Basique (Random), Glouton (NN) et Itératives (Reste))
1. **Random** : Génération aléatoire de solution.
2. **Nearest Neighbor (NN)** : Heuristique gloutonne basée sur le voisin le plus proche pour construire le tour.
3. **Smart Packing** : Algorithme de sélection d'objets basé sur un ratio profit/poids. Ici on prend en entrée un tour NN.
4. **2-Opt** : Amélioration du tour en échangeant deux arêtes. Ici on prend en entrée un tour NN et on effectue le Smart Packing après. À noter que 2-Opt ici est basé sur la distance uniquement, le poids étant pris en compte avec le Smart Packing.
5. **Packing Local Search (PLS)** : Amélioration du plan de collecte en testant l'ajout ou le retrait d'objets un par un. Ici on prend en entrée un tour NN + 2-Opt et un plan de collecte Smart Packing. Il termine après 1 minute ou si aucune amélioration n'est trouvée.
6. **Simulated Annealing (SA)** : Méta-heuristique combinant modifications du tour (2-Opt) et du plan de collecte (ajout/retrait d'objets) avec un critère d'acceptation probabiliste. Ici on part d'une solution PLS.

### Exactes
1. **PLNE** : Modélisation du KCTSP (Cumulative TSP with Knapsack Constraint) en PLNE et résolution avec le solveur open-source CBC via la bibliothèque PuLP. Utile pour des instances de petite taille (n < 15). Possibilité d'utiliser Gurobi pour exécuter sur des instances plus grandes avec une licence.
2. **Brute Force** : Recherche exhaustive de la meilleure combinaison tour + plan de collecte. Utile uniquement pour des instances très petites (n < 10).
---

<br><br>

#### Reformulation du projet

## 1. Formalisation des problèmes

Nous considérons deux versions du problème couplant routage et chargement. Ces deux versions consistent à déterminer un tour unique passant par toutes les villes et, pour chaque ville, décider quels objets collecter.

### Données communes (Input)
*   $N = \{0, \dots, n-1\}$ : ensemble des villes.
*   $d_{i,j}$ : distance entre la ville $i$ et la ville $j$.
*   Une ville $i$ contient un ensemble $M_i = \{1, \dots, m_i\}$ d'items.
*   Chaque item $k \in M_i$ possède :
    *   $p_{ik}$ : un profit (en €).
    *   $w_{ik}$ : un poids (en kg).
*   $C$ : Capacité maximale du véhicule (en kg).

### Variables de décision (Output)
*   **Le Tour :** Une permutation $\pi = (\pi_1, \dots, \pi_n)$ des villes, où $\pi_i$ est la $i$-ème ville visitée. Le cycle est fermé ($\pi_{n+1} = \pi_1$).
*   **Le Plan de collecte :** Une variable binaire $y_{ik} \in \{0,1\}$ valant 1 si l'item $k$ de la ville $i$ est collecté, 0 sinon.

### Contrainte et définition commune
La contrainte de sac-à-dos impose que le poids total ne dépasse jamais $C$ :

$$
\sum_{i=0}^{n-1} \sum_{k \in M_i} w_{ik} y_{ik} \le C
$$

---

### 1.1 Cumulative TSP with Knapsack Constraint (KCTSP)

KCTSP (Knapsack Constrained Traveling Salesman Problem) est une version simplifiée du TTP où le poids transporté n'affecte pas la vitesse du véhicule. L'objectif est de maximiser le profit total des objets collectés moins le coût de transport proportionnel au poids transporté et à la distance parcourue.

#### Formulation PLNE

**Données :**
*   $N = \{0, \dots, n-1\}$ : Ensemble des villes.
*   $d_{ij}$ : Distance entre les villes $i$ et $j$.
*   $p_{ik}$ : Profit de l'objet $k$ dans la ville $i$.
*   $w_{ik}$ : Poids de l'objet $k$ dans la ville $i$.
*   $C$ : Capacité maximale du véhicule (en kg).
*   $K_W$ : Coût unitaire (€/km/kg).
*   $M$ : Une très grande constante (Big-M), typiquement $M \ge 2 \times C$.

**Variables de décision :**
*   $x_{ij} \in \{0,1\}$ : 1 si l'arc $(i,j)$ est utilisé dans le tour.
*   $y_{ik} \in \{0,1\}$ : 1 si l'objet $k$ de la ville $i$ est collecté.
*   $w_i \ge 0$ : Poids total accumulé dans le véhicule après avoir visité la ville $i$.
*   $f_{ij} \ge 0$ : Poids transporté sur l'arc $(i,j)$. (Sera égal à $w_i$ si l'arc est utilisé, 0 sinon). Elle sert à calculer le coût de transport.
*   $u_i$ : Variable auxiliaire pour l'élimination des sous-tours (MTZ).

**Fonction Objective :** Maximiser (Profit Total - Coût de Transport)

$$
\text{Max } Z = \sum_{i \in N} \sum_{k \in M_i} p_{ik} y_{ik} - K_W \sum_{i \in N} \sum_{j \in N, j \ne i} d_{ij} f_{ij}
$$

**Contraintes :**

1.  **Structure du cycle (TSP) :**
    $$ \sum_{j \ne i} x_{ij} = 1 \quad \forall i \in N $$
    $$ \sum_{i \ne j} x_{ij} = 1 \quad \forall j \in N $$

2.  **Élimination des sous-tours (MTZ) :**
    $$ u_i - u_j + n \cdot x_{ij} \le n - 1 \quad \forall i,j \in \{1, \dots, n-1\}, i \ne j $$

3.  **Initialisation du poids (Départ vide) :**
    On suppose que le véhicule part de la ville 0 à vide.
    $$ w_0 = 0 $$

4.  **Propagation du poids (Contrainte Big-M) :**
    Si on va de $i$ à $j$, le poids en $j$ augmente du poids des objets pris en $j$.
    Soit $W^{picked}_j = \sum_{k \in M_j} w_{jk} y_{jk}$.
    $$ w_j \ge w_i + W^{picked}_j - M(1 - x_{ij}) \quad \forall i \in N, \forall j \in N \setminus \{0\}, j \ne i $$
    $$ w_j \le w_i + W^{picked}_j + M(1 - x_{ij}) \quad \forall i \in N, \forall j \in N \setminus \{0\}, j \ne i $$
    *(Note : Si $x_{ij}=1$, alors $w_j = w_i + W^{picked}_j$. Si $x_{ij}=0$, la contrainte est relâchée).*

5.  **Lien Poids transporté / Arc (Linearisation) :**
    La variable de coût $f_{ij}$ doit être égale à $w_i$ si l'arc est utilisé, 0 sinon.
    $$ f_{ij} \le w_i + M(1 - x_{ij}) \quad \forall i,j \in N, i \ne j $$
    $$ f_{ij} \ge w_i - M(1 - x_{ij}) \quad \forall i,j \in N, i \ne j $$
    $$ f_{ij} \le C \cdot x_{ij} \quad \forall i,j \in N, i \ne j $$

6.  **Capacité maximale (Sac à dos) :**
    $$ w_i \le C \quad \forall i \in N $$

*État de l'art : Fonction objective linéaire, modélisable par PLNE (Programmation Linéaire en Nombres Entiers).*

---

### 1.2 Traveling Thief Problem (TTP)

C'est la version standard de la littérature (CEC 2014). Ici, le poids ralentit le véhicule. L'objectif est de maximiser le profit tout en minimisant le coût de location du véhicule (temps total).

**Données supplémentaires :**
*   $v_{max}$ : Vitesse maximale (à vide).
*   $v_{min}$ : Vitesse minimale (à pleine charge $C$).
*   $K_d$ : Coût de location par unité de temps (ex: €/s).

**Modèle de vitesse :**
La vitesse $v$ décroît linéairement en fonction du poids. On pose la constante de décroissance $\nu = \frac{v_{max} - v_{min}}{C}$.

On note $W_{\pi_i}$ le poids total accumulé dans le véhicule **après** avoir visité la ville $\pi_i$ (c'est-à-dire en quittant $\pi_i$ vers $\pi_{i+1}$) :
$$
W_{\pi_i} = \sum_{j=1}^i \sum_{k \in M_{\pi_j}} w_{\pi_j k} y_{\pi_j k}
$$

La vitesse sur l'arête $(\pi_i, \pi_{i+1})$ est :
$$
v_{\pi_i} = v_{max} - \nu \cdot W_{\pi_i}
$$

**Fonction Objective (Non-linéaire) :**
Maximiser (Profit Total - Coût du Temps Total).
$$
\text{Max } \left( \sum_{i=1}^n \sum_{k \in M_i} p_{ik} y_{ik} \right) - K_d \left( \sum_{i=1}^{n-1} \frac{d_{\pi_i \pi_{i+1}}}{v_{\max} - \nu W_{\pi_i}} + \frac{d_{\pi_n \pi_1}}{v_{\max} - \nu W_{\pi_n}} \right)
$$
