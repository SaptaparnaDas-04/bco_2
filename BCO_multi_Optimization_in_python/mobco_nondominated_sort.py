"""
Non-dominated sorting and crowding distance for Multi-Objective Optimization
"""

import numpy as np


def fast_non_dominated_sort(fitness_values):
    """
    Perform fast non-dominated sorting on fitness values
    
    Parameters:
    -----------
    fitness_values : numpy.ndarray
        Matrix of fitness values (n x n_obj)
    
    Returns:
    --------
    fronts : list of lists
        Each front is a list of indices belonging to that Pareto front
    """
    
    n = len(fitness_values)
    domination_count = np.zeros(n)
    dominated_solutions = [[] for _ in range(n)]
    fronts = []
    
    # Calculate domination for each solution
    for i in range(n):
        for j in range(n):
            if i != j:
                if dominates(fitness_values[i], fitness_values[j]):
                    dominated_solutions[i].append(j)
                elif dominates(fitness_values[j], fitness_values[i]):
                    domination_count[i] += 1
        
        if domination_count[i] == 0:
            if not fronts:
                fronts.append([i])
            else:
                fronts[0].append(i)
    
    # Build subsequent fronts
    front_idx = 0
    while len(fronts[front_idx]) > 0:
        next_front = []
        for i in fronts[front_idx]:
            for j in dominated_solutions[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        front_idx += 1
        if next_front:
            fronts.append(next_front)
        else:
            break
    
    return fronts


def crowding_distance(fitness_values, front_indices):
    """
    Calculate crowding distance for solutions in a front
    
    Parameters:
    -----------
    fitness_values : numpy.ndarray
        Matrix of fitness values (n x n_obj)
    front_indices : list
        Indices of solutions in the current front
    
    Returns:
    --------
    distances : numpy.ndarray
        Crowding distance for each solution in the front
    """
    
    n_obj = fitness_values.shape[1]
    n_front = len(front_indices)
    distances = np.zeros(n_front)
    
    if n_front <= 2:
        distances[:] = np.inf
        return distances
    
    for obj in range(n_obj):
        # Sort by current objective
        sorted_indices = sorted(front_indices, key=lambda idx: fitness_values[idx, obj])
        
        # Set infinite distance for boundary points
        distances[0] = np.inf
        distances[-1] = np.inf
        
        # Normalize objective values
        f_max = fitness_values[sorted_indices[-1], obj]
        f_min = fitness_values[sorted_indices[0], obj]
        
        if f_max != f_min:
            for i in range(1, n_front - 1):
                idx = sorted_indices[i]
                prev_idx = sorted_indices[i - 1]
                next_idx = sorted_indices[i + 1]
                
                dist = (fitness_values[next_idx, obj] - fitness_values[prev_idx, obj]) / (f_max - f_min)
                distances[i] += dist
    
    return distances


def tournament_selection(fitness_values, front_indices, crowding_distances, tournament_size=2):
    """
    Tournament selection based on Pareto rank and crowding distance
    
    Returns:
    --------
    selected_idx : int
        Index of selected solution
    """
    
    candidates = np.random.choice(len(fitness_values), tournament_size, replace=False)
    best_idx = candidates[0]
    best_rank = get_rank(fitness_values, front_indices, best_idx)
    best_distance = crowding_distances[best_idx] if best_idx < len(crowding_distances) else 0
    
    for candidate in candidates[1:]:
        candidate_rank = get_rank(fitness_values, front_indices, candidate)
        candidate_distance = crowding_distances[candidate] if candidate < len(crowding_distances) else 0
        
        if candidate_rank < best_rank:
            best_idx = candidate
            best_rank = candidate_rank
            best_distance = candidate_distance
        elif candidate_rank == best_rank and candidate_distance > best_distance:
            best_idx = candidate
            best_distance = candidate_distance
    
    return best_idx


def get_rank(fitness_values, front_indices, idx):
    """
    Get Pareto rank of a solution
    """
    for rank, front in enumerate(front_indices):
        if idx in front:
            return rank
    return len(front_indices)


# Add this function to mobco_nondominated_sort.py if not already there

def dominates(a, b):
    """
    Check if solution a dominates solution b (for minimization)
    a dominates b if:
    - a is <= b in all objectives
    - a is < b in at least one objective
    """
    return np.all(a <= b) and np.any(a < b)


if __name__ == "__main__":
    # Test non-dominated sorting
    test_fitness = np.array([
        [1, 2], [2, 1], [3, 3], [1.5, 1.5], [2, 2]
    ])
    
    fronts = fast_non_dominated_sort(test_fitness)
    print(f"Pareto fronts: {fronts}")
    
    for i, front in enumerate(fronts):
        distances = crowding_distance(test_fitness, front)
        print(f"Front {i+1} crowding distances: {distances}")