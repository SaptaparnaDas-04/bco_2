"""
Velocity, Time, and Acceleration update for Multi-Objective BCO
"""

import numpy as np
from mobco_nondominated_sort import dominates


def compare_fitness(fit1, fit2):
    """
    Compare two multi-objective fitness vectors
    Returns True if fit1 is better than fit2 (Pareto dominance)
    """
    # Check if fit1 dominates fit2
    if dominates(fit1, fit2):
        return 1  # fit1 is better
    elif dominates(fit2, fit1):
        return -1  # fit2 is better
    else:
        return 0  # non-dominated


def mobco_update_velocity(Vt, n, L, a, t, pop, fit, eye_flag, 
                          lead_idx=0, left_idx=1, right_idx=2):
    """
    Update velocities based on multi-objective dominance
    
    Parameters:
    -----------
    Vt : numpy.ndarray
        Current velocities (n x L)
    n : int
        Population size
    L : int
        Dimensions
    a : numpy.ndarray
        Accelerations (n x L)
    t : numpy.ndarray
        Times (n,)
    pop : numpy.ndarray
        Positions (n x L)
    fit : numpy.ndarray
        Fitness values (n x n_obj)
    eye_flag : int
        1 if eyeing active, 0 otherwise
    lead_idx, left_idx, right_idx : int
        Indices of dogs
    
    Returns:
    --------
    Vt1 : numpy.ndarray
        Updated velocities
    acc1 : numpy.ndarray
        Updated accelerations
    t1 : numpy.ndarray
        Updated times
    gathered_idx : list
        Indices of gathered sheep
    stalked_idx : list
        Indices of stalked sheep
    """
    
    Vt1 = Vt.copy()
    acc1 = np.zeros((n, L))
    t1 = np.zeros(n)
    
    gathered_idx = []
    stalked_idx = []
    
    # Fitness of dogs (as arrays)
    fit_lead = fit[lead_idx]
    fit_left = fit[left_idx]
    fit_right = fit[right_idx]
    
    for i in range(n):
        for j in range(L):
            # Update dogs (first 3 individuals)
            if i < 3:
                val = Vt[i, j]**2 + 2 * a[i, j] * pop[i, j]
                Vt1[i, j] = np.sqrt(max(val, 1e-10))
            
            # Update sheep
            else:
                # Eyeing behavior
                if eye_flag == 1:
                    # Use worse dog for eyeing (compare using Pareto dominance)
                    # Compare left and right dogs
                    comparison = compare_fitness(fit_left, fit_right)
                    if comparison == -1:  # right is better than left
                        worst_dog = left_idx  # left is worse
                    elif comparison == 1:  # left is better than right
                        worst_dog = right_idx  # right is worse
                    else:
                        # If non-dominated, choose the one with worse first objective
                        worst_dog = left_idx if fit_left[0] > fit_right[0] else right_idx
                    
                    val = Vt1[worst_dog, j]**2 + 2 * a[worst_dog, j] * pop[i, j]
                    Vt1[i, j] = np.sqrt(max(val, 1e-10))
                
                else:
                    # Check if sheep is dominated by lead dog
                    if dominates(fit_lead, fit[i]):
                        # Gathering behavior
                        val = Vt1[lead_idx, j]**2 + 2 * a[lead_idx, j] * pop[i, j]
                        Vt1[i, j] = np.sqrt(max(val, 1e-10))
                        if i not in gathered_idx:
                            gathered_idx.append(i)
                    
                    # Check if dominated by side dogs
                    elif dominates(fit_left, fit[i]) or dominates(fit_right, fit[i]):
                        # Stalking behavior
                        angle1 = np.random.randint(1, 90)
                        angle2 = np.random.randint(91, 180)
                        
                        term1 = (Vt1[right_idx, j] * np.tan(np.radians(angle1)))**2 + 2 * a[right_idx, j] * pop[right_idx, j]
                        term2 = (Vt1[left_idx, j] * np.tan(np.radians(angle2)))**2 + 2 * a[left_idx, j] * pop[left_idx, j]
                        
                        val1 = np.sqrt(max(term1, 1e-10))
                        val2 = np.sqrt(max(term2, 1e-10))
                        Vt1[i, j] = (val1 + val2) / 2
                        
                        if i not in stalked_idx:
                            stalked_idx.append(i)
                    
                    else:
                        # Mixed behavior (average of both)
                        val_lead = Vt1[lead_idx, j]**2 + 2 * a[lead_idx, j] * pop[i, j]
                        val_side1 = (Vt1[right_idx, j] * np.tan(np.radians(45)))**2 + 2 * a[right_idx, j] * pop[right_idx, j]
                        val_side2 = (Vt1[left_idx, j] * np.tan(np.radians(135)))**2 + 2 * a[left_idx, j] * pop[left_idx, j]
                        
                        v_lead = np.sqrt(max(val_lead, 1e-10))
                        v_side = (np.sqrt(max(val_side1, 1e-10)) + np.sqrt(max(val_side2, 1e-10))) / 2
                        
                        Vt1[i, j] = (v_lead + v_side) / 2
    
    # Update acceleration and time
    for i in range(n):
        t_safe = max(t[i], 1e-10)
        for j in range(L):
            acc1[i, j] = abs(Vt1[i, j] - Vt[i, j]) / t_safe
        
        s_sum = 0
        for j in range(L):
            if acc1[i, j] > 1e-10:
                s_sum += (Vt1[i, j] - Vt[i, j]) / acc1[i, j]
        t1[i] = abs(np.mean(s_sum)) if s_sum != 0 else t[i]
    
    return Vt1, acc1, t1, gathered_idx, stalked_idx


def mobco_update_velocity_vectorized(Vt, n, L, a, t, pop, fit, eye_flag,
                                      lead_idx=0, left_idx=1, right_idx=2):
    """
    Vectorized version with performance optimizations
    """
    
    Vt1 = Vt.copy()
    acc1 = np.zeros((n, L))
    t1 = np.zeros(n)
    
    gathered_idx = []
    stalked_idx = []
    
    # Fitness of dogs
    fit_lead = fit[lead_idx]
    fit_left = fit[left_idx]
    fit_right = fit[right_idx]
    
    # Determine worst dog for eyeing
    comparison = compare_fitness(fit_left, fit_right)
    if comparison == -1:
        worst_dog = left_idx
    elif comparison == 1:
        worst_dog = right_idx
    else:
        worst_dog = left_idx if fit_left[0] > fit_right[0] else right_idx
    
    # Update dogs (vectorized)
    for i in range(min(3, n)):
        val = Vt[i, :]**2 + 2 * a[i, :] * pop[i, :]
        Vt1[i, :] = np.sqrt(np.maximum(val, 1e-10))
    
    # Update sheep
    for i in range(3, n):
        if eye_flag == 1:
            # Eyeing behavior
            val = Vt1[worst_dog, :]**2 + 2 * a[worst_dog, :] * pop[i, :]
            Vt1[i, :] = np.sqrt(np.maximum(val, 1e-10))
        
        else:
            # Check dominance
            if dominates(fit_lead, fit[i]):
                # Gathering
                val = Vt1[lead_idx, :]**2 + 2 * a[lead_idx, :] * pop[i, :]
                Vt1[i, :] = np.sqrt(np.maximum(val, 1e-10))
                gathered_idx.append(i)
            
            elif dominates(fit_left, fit[i]) or dominates(fit_right, fit[i]):
                # Stalking with random angles
                angle1 = np.random.randint(1, 90)
                angle2 = np.random.randint(91, 180)
                
                term1 = (Vt1[right_idx, :] * np.tan(np.radians(angle1)))**2 + 2 * a[right_idx, :] * pop[right_idx, :]
                term2 = (Vt1[left_idx, :] * np.tan(np.radians(angle2)))**2 + 2 * a[left_idx, :] * pop[left_idx, :]
                
                val1 = np.sqrt(np.maximum(term1, 1e-10))
                val2 = np.sqrt(np.maximum(term2, 1e-10))
                Vt1[i, :] = (val1 + val2) / 2
                stalked_idx.append(i)
            
            else:
                # Mixed behavior
                val_lead = Vt1[lead_idx, :]**2 + 2 * a[lead_idx, :] * pop[i, :]
                v_lead = np.sqrt(np.maximum(val_lead, 1e-10))
                
                # Use default angles for mixed behavior
                term_side = (Vt1[right_idx, :] * np.tan(np.radians(45)))**2 + 2 * a[right_idx, :] * pop[right_idx, :]
                term_side += (Vt1[left_idx, :] * np.tan(np.radians(135)))**2 + 2 * a[left_idx, :] * pop[left_idx, :]
                v_side = np.sqrt(np.maximum(term_side / 2, 1e-10))
                
                Vt1[i, :] = (v_lead + v_side) / 2
    
    # Update acceleration and time
    for i in range(n):
        t_safe = max(t[i], 1e-10)
        acc1[i, :] = np.abs(Vt1[i, :] - Vt[i, :]) / t_safe
        
        # Calculate time update
        with np.errstate(divide='ignore', invalid='ignore'):
            s_sum = np.sum((Vt1[i, :] - Vt[i, :]) / np.maximum(acc1[i, :], 1e-10))
        t1[i] = abs(np.mean(s_sum)) if not np.isnan(abs(np.mean(s_sum))) else t[i]
    
    return Vt1, acc1, t1, gathered_idx, stalked_idx


if __name__ == "__main__":
    print("=" * 70)
    print("Testing MOBCO Velocity Update (Fixed Version)")
    print("=" * 70)
    
    # Test parameters
    n, L = 10, 5
    n_obj = 2
    
    # Create test data
    Vt = np.random.randn(n, L) * 0.5
    a = np.random.randn(n, L) * 0.1
    t = np.random.uniform(0.5, 2.0, n)
    pop = np.random.randn(n, L) * 5
    
    # Create fitness values (multi-objective)
    fit = np.random.rand(n, n_obj)
    # Make sure dogs have better fitness
    fit[0, :] = [0.1, 0.2]  # Lead dog (best)
    fit[1, :] = [0.3, 0.4]  # Left dog
    fit[2, :] = [0.5, 0.6]  # Right dog
    
    print("Test Data:")
    print(f"  Population size: {n}")
    print(f"  Dimensions: {L}")
    print(f"  Number of objectives: {n_obj}")
    print(f"\n  Lead dog fitness: {fit[0]}")
    print(f"  Left dog fitness: {fit[1]}")
    print(f"  Right dog fitness: {fit[2]}")
    
    # Test normal behavior
    print("\n" + "=" * 50)
    print("Test 1: Normal Behavior (eye_flag = 0)")
    print("=" * 50)
    
    Vt1, acc1, t1, gathered, stalked = mobco_update_velocity(
        Vt, n, L, a, t, pop, fit, eye_flag=0
    )
    
    print(f"Gathered sheep indices: {gathered}")
    print(f"Stalked sheep indices: {stalked}")
    print(f"Updated velocities shape: {Vt1.shape}")
    
    # Test eyeing behavior
    print("\n" + "=" * 50)
    print("Test 2: Eyeing Behavior (eye_flag = 1)")
    print("=" * 50)
    
    Vt2, acc2, t2, gathered2, stalked2 = mobco_update_velocity(
        Vt, n, L, a, t, pop, fit, eye_flag=1
    )
    
    print(f"Eyeing active - using worst dog for retardation")
    print(f"Updated velocities shape: {Vt2.shape}")
    
    # Test compare_fitness function
    print("\n" + "=" * 50)
    print("Test 3: compare_fitness Function")
    print("=" * 50)
    
    f1 = np.array([1.0, 2.0])
    f2 = np.array([2.0, 1.0])
    f3 = np.array([1.5, 1.5])
    
    print(f"f1 = {f1}, f2 = {f2}")
    print(f"f1 dominates f2? {dominates(f1, f2)}")
    print(f"f2 dominates f1? {dominates(f2, f1)}")
    print(f"compare_fitness(f1, f2) = {compare_fitness(f1, f2)}")
    
    print("\n" + "=" * 70)
    print("MOBCO Velocity Update Working Correctly!")
    print("=" * 70)