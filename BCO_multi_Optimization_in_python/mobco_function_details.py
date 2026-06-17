"""
Multi-Objective Benchmark Functions for MOBCO
ZDT and DTLZ families
"""

import numpy as np


def mobco_func_details(fname, n_obj=2):
    """
    Returns objective function, bounds, and dimension
    
    Parameters:
    -----------
    fname : str
        Function name ('zdt1', 'zdt2', 'zdt3', 'zdt4', 'zdt6', 'dtlz1', 'dtlz2')
    n_obj : int
        Number of objectives (2 or 3)
    
    Returns:
    --------
    fobj : function
        Multi-objective function
    lb : float
        Lower bound
    ub : float
        Upper bound
    dim : int
        Number of decision variables
    """
    
    if fname == 'zdt1':
        fobj = lambda x: zdt1(x)
        lb = 0
        ub = 1
        dim = 30
        
    elif fname == 'zdt2':
        fobj = lambda x: zdt2(x)
        lb = 0
        ub = 1
        dim = 30
        
    elif fname == 'zdt3':
        fobj = lambda x: zdt3(x)
        lb = 0
        ub = 1
        dim = 30
        
    elif fname == 'zdt4':
        fobj = lambda x: zdt4(x)
        lb = 0
        ub = 1
        dim = 10
        
    elif fname == 'zdt6':
        fobj = lambda x: zdt6(x)
        lb = 0
        ub = 1
        dim = 10
        
    elif fname == 'dtlz1' and n_obj == 3:
        fobj = lambda x: dtlz1(x, 3)
        lb = 0
        ub = 1
        dim = 12
        
    elif fname == 'dtlz2' and n_obj == 3:
        fobj = lambda x: dtlz2(x, 3)
        lb = 0
        ub = 1
        dim = 12
        
    else:
        raise ValueError(f"Unknown function: {fname}")
    
    return fobj, lb, ub, dim


def zdt1(x):
    """ZDT1 function - 2 objectives, convex Pareto front"""
    n = len(x)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / (n - 1)
    h = 1 - np.sqrt(f1 / g)
    f2 = g * h
    return np.array([f1, f2])


def zdt2(x):
    """ZDT2 function - 2 objectives, non-convex Pareto front"""
    n = len(x)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / (n - 1)
    h = 1 - (f1 / g)**2
    f2 = g * h
    return np.array([f1, f2])


def zdt3(x):
    """ZDT3 function - 2 objectives, disconnected Pareto front"""
    n = len(x)
    f1 = x[0]
    g = 1 + 9 * np.sum(x[1:]) / (n - 1)
    h = 1 - np.sqrt(f1 / g) - (f1 / g) * np.sin(10 * np.pi * f1)
    f2 = g * h
    return np.array([f1, f2])


def zdt4(x):
    """ZDT4 function - 2 objectives, many local Pareto fronts"""
    n = len(x)
    f1 = x[0]
    
    g_sum = 0
    for i in range(1, n):
        g_sum += x[i]**2 - 10 * np.cos(4 * np.pi * x[i])
    g = 1 + 10 * (n - 1) + g_sum
    
    h = 1 - np.sqrt(f1 / g)
    f2 = g * h
    return np.array([f1, f2])


def zdt6(x):
    """ZDT6 function - 2 objectives, non-uniform density"""
    n = len(x)
    f1 = 1 - np.exp(-4 * x[0]) * np.sin(6 * np.pi * x[0])**6
    
    g_sum = 0
    for i in range(1, n):
        g_sum += x[i]
    g = 1 + 9 * (g_sum / (n - 1))**0.25
    
    h = 1 - (f1 / g)**2
    f2 = g * h
    return np.array([f1, f2])


def dtlz1(x, M=3):
    """DTLZ1 function - M objectives, linear Pareto front"""
    n = len(x)
    k = n - M + 1
    
    g_sum = 0
    for i in range(n - k, n):
        g_sum += (x[i] - 0.5)**2 - np.cos(20 * np.pi * (x[i] - 0.5))
    g = 100 * (k + g_sum)
    
    f = np.zeros(M)
    for i in range(M):
        f[i] = 0.5 * (1 + g)
        for j in range(M - i - 1):
            f[i] *= x[j]
        if i > 0:
            f[i] *= (1 - x[M - i - 1])
    
    return f


def dtlz2(x, M=3):
    """DTLZ2 function - M objectives, concave Pareto front"""
    n = len(x)
    k = n - M + 1
    
    g_sum = 0
    for i in range(n - k, n):
        g_sum += (x[i] - 0.5)**2
    g = g_sum
    
    f = np.zeros(M)
    for i in range(M):
        f[i] = (1 + g)
        for j in range(M - i - 1):
            f[i] *= np.cos(x[j] * np.pi / 2)
        if i > 0:
            f[i] *= np.sin(x[M - i - 1] * np.pi / 2)
    
    return f


if __name__ == "__main__":
    # Test ZDT1
    x = np.random.rand(30)
    fitness = zdt1(x)
    print(f"ZDT1 test: {fitness}")
    
    # Test DTLZ1
    x_dtlz = np.random.rand(12)
    fitness_dtlz = dtlz1(x_dtlz, 3)
    print(f"DTLZ1 test: {fitness_dtlz}")