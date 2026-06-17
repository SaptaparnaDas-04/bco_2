"""
Herding function for Multi-Objective Border Collie Optimization
Sorts population by Pareto rank and crowding distance
"""

import numpy as np
from mobco_nondominated_sort import fast_non_dominated_sort, crowding_distance


def mobco_herding(pop, Vt, fit, n, L, acc, t):
    """
    Sort population based on Pareto rank and crowding distance
    Best individuals (dogs) come first
    
    Parameters:
    -----------
    pop : numpy.ndarray
        Population positions (n x L)
    Vt : numpy.ndarray
        Velocities (n x L)
    fit : numpy.ndarray
        Fitness values (n x n_obj)
    n : int
        Population size
    L : int
        Dimensions
    acc : numpy.ndarray
        Accelerations (n x L)
    t : numpy.ndarray
        Times (n,)
    
    Returns:
    --------
    sorted_pop, sorted_Vt, sorted_fit, sorted_acc, sorted_t : sorted arrays
    """
    
    # Perform non-dominated sorting
    fronts = fast_non_dominated_sort(fit)
    
    # Calculate crowding distance for each front
    all_distances = np.zeros(n)
    for front in fronts:
        distances = crowding_distance(fit, front)
        for i, idx in enumerate(front):
            all_distances[idx] = distances[i]
    
    # Create sorting key: (rank, -crowding_distance)
    ranks = np.zeros(n)
    for rank, front in enumerate(fronts):
        for idx in front:
            ranks[idx] = rank
    
    # Sort indices by rank first, then by crowding distance (descending)
    sorted_indices = sorted(range(n), key=lambda i: (ranks[i], -all_distances[i]))
    
    # Reorder all arrays
    sorted_pop = pop[sorted_indices, :]
    sorted_Vt = Vt[sorted_indices, :]
    sorted_fit = fit[sorted_indices, :]
    sorted_acc = acc[sorted_indices, :]
    sorted_t = t[sorted_indices]
    
    return sorted_pop, sorted_Vt, sorted_fit, sorted_acc, sorted_t


def get_dogs_and_sheep(pop, Vt, fit, acc, t, n_dogs=3):
    """
    Separate dogs (best individuals) from sheep
    
    Returns:
    --------
    dogs_pop, dogs_Vt, dogs_fit, dogs_acc, dogs_t
    sheep_pop, sheep_Vt, sheep_fit, sheep_acc, sheep_t
    """
    
    sorted_pop, sorted_Vt, sorted_fit, sorted_acc, sorted_t = mobco_herding(
        pop, Vt, fit, len(pop), pop.shape[1], acc, t
    )
    
    dogs_pop = sorted_pop[:n_dogs, :]
    dogs_Vt = sorted_Vt[:n_dogs, :]
    dogs_fit = sorted_fit[:n_dogs, :]
    dogs_acc = sorted_acc[:n_dogs, :]
    dogs_t = sorted_t[:n_dogs]
    
    sheep_pop = sorted_pop[n_dogs:, :]
    sheep_Vt = sorted_Vt[n_dogs:, :]
    sheep_fit = sorted_fit[n_dogs:, :]
    sheep_acc = sorted_acc[n_dogs:, :]
    sheep_t = sorted_t[n_dogs:]
    
    return (dogs_pop, dogs_Vt, dogs_fit, dogs_acc, dogs_t,
            sheep_pop, sheep_Vt, sheep_fit, sheep_acc, sheep_t)


if __name__ == "__main__":
    # Test herding
    n = 10
    L = 5
    n_obj = 2
    
    pop = np.random.randn(n, L)
    Vt = np.random.randn(n, L)
    fit = np.random.rand(n, n_obj)
    acc = np.random.randn(n, L)
    t = np.random.rand(n)
    
    sorted_pop, sorted_Vt, sorted_fit, sorted_acc, sorted_t = mobco_herding(
        pop, Vt, fit, n, L, acc, t
    )
    
    print(f"Original fitness:\n{fit[:3]}")
    print(f"Sorted fitness (first 3, best):\n{sorted_fit[:3]}")