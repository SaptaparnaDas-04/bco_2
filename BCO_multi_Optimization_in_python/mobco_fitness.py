"""
Fitness calculation for Multi-Objective Border Collie Optimization
"""

import numpy as np


def mobco_fitness(population, n, dim, fobj, n_obj):
    """
    Calculate multi-objective fitness for all individuals
    
    Parameters:
    -----------
    population : numpy.ndarray
        Population matrix (n x dim)
    n : int
        Population size
    dim : int
        Number of dimensions
    fobj : function
        Multi-objective function (returns array of n_obj values)
    n_obj : int
        Number of objectives
    
    Returns:
    --------
    fitness : numpy.ndarray
        Fitness matrix (n x n_obj)
    """
    
    fitness = np.zeros((n, n_obj))
    
    for i in range(n):
        fitness[i, :] = fobj(population[i, :])
    
    return fitness


def dominates(a, b):
    """
    Check if solution a dominates solution b (for minimization)
    
    Returns:
    --------
    bool : True if a dominates b
    """
    return np.all(a <= b) and np.any(a < b)


def is_non_dominated(fitness_values, idx, population_indices=None):
    """
    Check if solution at idx is non-dominated
    """
    for i in range(len(fitness_values)):
        if i != idx:
            if dominates(fitness_values[i], fitness_values[idx]):
                return False
    return True


if __name__ == "__main__":
    from mobco_function_details import zdt1
    
    pop = np.random.rand(10, 30)
    fitness = mobco_fitness(pop, 10, 30, zdt1, 2)
    print(f"Fitness shape: {fitness.shape}")
    print(f"First individual fitness: {fitness[0]}")