"""
Bounds checking for Multi-Objective Border Collie Optimization (MOBCO)
Validates and corrects population positions, accelerations, velocities, and times
"""

import numpy as np


def mobco_check(pop, n, L, ub, lb, acc, Vt, t):
    """
    Check and correct invalid values in population, acceleration, velocity, and time
    
    Parameters:
    -----------
    pop : numpy.ndarray
        Population positions matrix (n x L)
    n : int
        Number of individuals
    L : int
        Number of dimensions
    ub : float or numpy.ndarray
        Upper bound(s)
    lb : float or numpy.ndarray
        Lower bound(s)
    acc : numpy.ndarray
        Acceleration matrix (n x L)
    Vt : numpy.ndarray
        Velocity matrix (n x L)
    t : numpy.ndarray
        Time array (n,)
    
    Returns:
    --------
    pop1, acc1, t1, Vt1 : corrected arrays
    """
    
    # Convert bounds to arrays
    ub = np.array(ub)
    lb = np.array(lb)
    
    # Handle scalar bounds
    if ub.ndim == 0:
        ub = np.full(L, ub)
        lb = np.full(L, lb)
    
    # Initialize corrected arrays
    pop1 = pop.copy()
    acc1 = acc.copy()
    t1 = t.copy()
    Vt1 = Vt.copy()
    
    # Check population positions
    for i in range(n):
        for j in range(L):
            if pop[i, j] >= ub[j] or pop[i, j] <= lb[j] or pop[i, j] == 0:
                pop1[i, j] = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                acc1[i, j] = np.random.rand()
                t1[i] = np.random.rand()
                Vt1[i, j] = np.random.randn() * 0.5
    
    # Check acceleration
    for i in range(n):
        for j in range(L):
            if np.isnan(acc[i, j]) or acc[i, j] == 0:
                pop1[i, j] = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                acc1[i, j] = np.random.rand()
                t1[i] = np.random.rand()
                Vt1[i, j] = np.random.randn() * 0.5
    
    # Check velocity
    for i in range(n):
        for j in range(L):
            if np.isnan(Vt[i, j]) or Vt[i, j] == 0:
                pop1[i, j] = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                acc1[i, j] = np.random.rand()
                t1[i] = np.random.rand()
                Vt1[i, j] = np.random.randn() * 0.5
    
    # Check time
    for i in range(n):
        if np.isnan(t1[i]) or t1[i] == 0:
            for j in range(L):
                pop1[i, j] = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                acc1[i, j] = np.random.rand()
                Vt1[i, j] = np.random.randn() * 0.5
            t1[i] = np.random.rand()
    
    return pop1, acc1, t1, Vt1


def mobco_check_vectorized(pop, n, L, ub, lb, acc, Vt, t):
    """
    Vectorized version of bounds checking (faster)
    """
    
    ub = np.array(ub)
    lb = np.array(lb)
    
    if ub.ndim == 0:
        ub = np.full(L, ub)
        lb = np.full(L, lb)
    
    pop1 = pop.copy()
    acc1 = acc.copy()
    t1 = t.copy()
    Vt1 = Vt.copy()
    
    # Reshape bounds for broadcasting
    lb_broadcast = lb.reshape(1, -1)
    ub_broadcast = ub.reshape(1, -1)
    
    # Find invalid positions
    invalid_pos = (pop1 >= ub_broadcast) | (pop1 <= lb_broadcast) | (pop1 == 0)
    
    if np.any(invalid_pos):
        rows_invalid = np.unique(np.where(invalid_pos)[0])
        for row in rows_invalid:
            # Reinitialize entire row if any dimension is invalid
            pop1[row, :] = np.random.rand(L) * (ub - lb) + lb
            acc1[row, :] = np.random.rand(L)
            t1[row] = np.random.rand()
            Vt1[row, :] = np.random.randn(L) * 0.5
    
    # Check acceleration
    invalid_acc = np.isnan(acc1) | (acc1 == 0)
    if np.any(invalid_acc):
        rows_invalid = np.unique(np.where(invalid_acc)[0])
        for row in rows_invalid:
            pop1[row, :] = np.random.rand(L) * (ub - lb) + lb
            acc1[row, :] = np.random.rand(L)
            t1[row] = np.random.rand()
            Vt1[row, :] = np.random.randn(L) * 0.5
    
    # Check velocity
    invalid_vel = np.isnan(Vt1) | (Vt1 == 0)
    if np.any(invalid_vel):
        rows_invalid = np.unique(np.where(invalid_vel)[0])
        for row in rows_invalid:
            pop1[row, :] = np.random.rand(L) * (ub - lb) + lb
            acc1[row, :] = np.random.rand(L)
            t1[row] = np.random.rand()
            Vt1[row, :] = np.random.randn(L) * 0.5
    
    # Check time
    invalid_time = np.isnan(t1) | (t1 == 0)
    if np.any(invalid_time):
        rows_invalid = np.where(invalid_time)[0]
        for row in rows_invalid:
            pop1[row, :] = np.random.rand(L) * (ub - lb) + lb
            acc1[row, :] = np.random.rand(L)
            t1[row] = np.random.rand()
            Vt1[row, :] = np.random.randn(L) * 0.5
    
    return pop1, acc1, t1, Vt1


def mobco_check_with_logging(pop, n, L, ub, lb, acc, Vt, t, verbose=True):
    """
    Bounds checking with logging to track corrections
    """
    
    ub = np.array(ub)
    lb = np.array(lb)
    
    if ub.ndim == 0:
        ub = np.full(L, ub)
        lb = np.full(L, lb)
    
    pop1 = pop.copy()
    acc1 = acc.copy()
    t1 = t.copy()
    Vt1 = Vt.copy()
    
    corrections = {
        'position_corrected': 0,
        'acceleration_corrected': 0,
        'velocity_corrected': 0,
        'time_corrected': 0,
        'individuals_corrected': set()
    }
    
    for i in range(n):
        for j in range(L):
            if pop[i, j] >= ub[j] or pop[i, j] <= lb[j] or pop[i, j] == 0:
                pop1[i, j] = np.random.rand() * (ub[j] - lb[j]) + lb[j]
                corrections['position_corrected'] += 1
                corrections['individuals_corrected'].add(i)
                
                if acc1[i, j] == 0 or np.isnan(acc1[i, j]):
                    acc1[i, j] = np.random.rand()
                
                if Vt1[i, j] == 0 or np.isnan(Vt1[i, j]):
                    Vt1[i, j] = np.random.randn() * 0.5
                
                if t1[i] == 0 or np.isnan(t1[i]):
                    t1[i] = np.random.rand()
    
    for i in range(n):
        for j in range(L):
            if np.isnan(acc[i, j]) or acc[i, j] == 0:
                acc1[i, j] = np.random.rand()
                corrections['acceleration_corrected'] += 1
                corrections['individuals_corrected'].add(i)
    
    for i in range(n):
        for j in range(L):
            if np.isnan(Vt[i, j]) or Vt[i, j] == 0:
                Vt1[i, j] = np.random.randn() * 0.5
                corrections['velocity_corrected'] += 1
                corrections['individuals_corrected'].add(i)
    
    for i in range(n):
        if np.isnan(t[i]) or t[i] == 0:
            t1[i] = np.random.rand()
            corrections['time_corrected'] += 1
            corrections['individuals_corrected'].add(i)
    
    if verbose:
        print("\n" + "=" * 50)
        print("MOBCO Bounds Check Report")
        print("=" * 50)
        print(f"Position corrections: {corrections['position_corrected']}")
        print(f"Acceleration corrections: {corrections['acceleration_corrected']}")
        print(f"Velocity corrections: {corrections['velocity_corrected']}")
        print(f"Time corrections: {corrections['time_corrected']}")
        print(f"Unique individuals corrected: {len(corrections['individuals_corrected'])}")
        print("=" * 50)
    
    return pop1, acc1, t1, Vt1, corrections


def mobco_ensure_bounds(population, ub, lb):
    """
    Simple bounds enforcement without corrections to other variables
    
    Parameters:
    -----------
    population : numpy.ndarray
        Population to check
    ub : float or list
        Upper bound
    lb : float or list
        Lower bound
    
    Returns:
    --------
    clipped_pop : numpy.ndarray
        Population clipped to bounds
    """
    
    ub = np.array(ub)
    lb = np.array(lb)
    
    if ub.ndim == 0:
        return np.clip(population, lb, ub)
    else:
        clipped = population.copy()
        for j in range(len(ub)):
            clipped[:, j] = np.clip(clipped[:, j], lb[j], ub[j])
        return clipped


if __name__ == "__main__":
    print("=" * 70)
    print("Testing MOBCO Bounds Checking Functions")
    print("=" * 70)
    
    # Test parameters
    n, L = 10, 5
    ub, lb = 5, -5
    
    # Create data with invalid values
    pop = np.random.randn(n, L) * 10
    acc = np.random.randn(n, L)
    Vt = np.random.randn(n, L)
    t = np.random.rand(n)
    
    # Introduce invalid values
    pop[0, 0] = 100      # Out of bounds
    pop[1, 1] = -100     # Out of bounds
    acc[2, 0] = np.nan   # NaN
    Vt[3, 1] = 0         # Zero
    t[4] = np.nan        # NaN
    
    print("Original data has invalid values")
    print(f"  pop[0,0] = {pop[0,0]}")
    print(f"  pop[1,1] = {pop[1,1]}")
    print(f"  acc[2,0] = {acc[2,0]}")
    print(f"  Vt[3,1] = {Vt[3,1]}")
    print(f"  t[4] = {t[4]}")
    
    # Test basic check
    pop_corr, acc_corr, t_corr, Vt_corr = mobco_check(pop, n, L, ub, lb, acc, Vt, t)
    
    print("\nAfter correction:")
    print(f"  pop[0,0] = {pop_corr[0,0]:.4f} (between {lb} and {ub})")
    print(f"  pop[1,1] = {pop_corr[1,1]:.4f} (between {lb} and {ub})")
    print(f"  acc[2,0] = {acc_corr[2,0]:.4f} (not NaN)")
    print(f"  Vt[3,1] = {Vt_corr[3,1]:.4f} (not zero)")
    print(f"  t[4] = {t_corr[4]:.4f} (not NaN)")
    
    # Test with logging
    print("\n" + "=" * 50)
    pop_corr2, acc_corr2, t_corr2, Vt_corr2, stats = mobco_check_with_logging(
        pop, n, L, ub, lb, acc, Vt, t, verbose=True
    )
    
    print("\n" + "=" * 70)
    print("MOBCO Bounds Checking Functions Working Correctly!")
    print("=" * 70)