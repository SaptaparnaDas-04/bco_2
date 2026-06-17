"""
Population initialization for Multi-Objective Border Collie Optimization
"""

import numpy as np


def mobco_generate(n, L, ub, lb):
    """
    Generate initial random population
    
    Parameters:
    -----------
    n : int
        Population size
    L : int
        Number of dimensions
    ub : float or list
        Upper bound(s)
    lb : float or list
        Lower bound(s)
    
    Returns:
    --------
    M : numpy.ndarray
        Population matrix (n x L)
    acc : numpy.ndarray
        Random acceleration matrix (n x L)
    """
    
    ub = np.array(ub)
    lb = np.array(lb)
    
    # Handle scalar bounds
    if ub.ndim == 0:
        ub = np.full(L, ub)
        lb = np.full(L, lb)
    
    # Initialize population
    M = np.zeros((n, L))
    for i in range(L):
        M[:, i] = np.random.rand(n) * (ub[i] - lb[i]) + lb[i]
    
    # Random acceleration
    acc = np.random.rand(n, L)
    
    return M, acc


def mobco_generate_with_dogs(n_dogs=3, n_sheep=27, L=30, ub=1, lb=0):
    """
    Generate population with explicit dog and sheep separation
    
    Returns:
    --------
    population : numpy.ndarray
        Full population (dogs first, then sheep)
    dog_positions : numpy.ndarray
        Positions of dogs
    sheep_positions : numpy.ndarray
        Positions of sheep
    """
    n = n_dogs + n_sheep
    population, acc = mobco_generate(n, L, ub, lb)
    
    dog_positions = population[:n_dogs, :]
    sheep_positions = population[n_dogs:, :]
    
    return population, dog_positions, sheep_positions, acc


if __name__ == "__main__":
    pop, acc = mobco_generate(30, 10, 1, 0)
    print(f"Population shape: {pop.shape}")
    print(f"First individual: {pop[0, :5]}...")