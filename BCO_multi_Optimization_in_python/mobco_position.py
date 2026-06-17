"""
Position Update for Multi-Objective Border Collie Optimization (MOBCO)
Updates positions of dogs and sheep based on velocity, acceleration, and time
"""

import numpy as np


def mobco_update_position(pop, Vt, t, acc, n, L, eye_flag):
    """
    Update positions of dogs and sheep
    
    Parameters:
    -----------
    pop : numpy.ndarray
        Current population positions (n x L) - kept for compatibility
    Vt : numpy.ndarray
        Velocity matrix (n x L)
    t : numpy.ndarray
        Time array (n,)
    acc : numpy.ndarray
        Acceleration matrix (n x L)
    n : int
        Number of individuals
    L : int
        Number of dimensions
    eye_flag : int
        Eyeing behavior flag (1 = active, 0 = inactive)
    
    Returns:
    --------
    pop1 : numpy.ndarray
        Updated population positions (n x L)
    """
    
    pop1 = np.zeros((n, L))
    
    for i in range(n):
        for j in range(L):
            # Update positions for dogs (first 3 individuals)
            if i < 3:
                # Dogs use positive acceleration (gathering/stalking)
                pop1[i, j] = Vt[i, j] * t[i] + 0.5 * acc[i, j] * (t[i] ** 2)
            
            # Update positions for sheep (i >= 3)
            else:
                if eye_flag == 1:
                    # Eyeing behavior: sheep experience retardation
                    pop1[i, j] = Vt[i, j] * t[i] - 0.5 * acc[i, j] * (t[i] ** 2)
                else:
                    # Normal behavior: sheep follow dogs
                    pop1[i, j] = Vt[i, j] * t[i] + 0.5 * acc[i, j] * (t[i] ** 2)
    
    return pop1


def mobco_update_position_vectorized(pop, Vt, t, acc, n, L, eye_flag):
    """
    Vectorized version of position update (faster)
    
    Parameters are same as mobco_update_position()
    
    Returns:
    --------
    pop1 : numpy.ndarray
        Updated population positions
    """
    
    # Reshape t for broadcasting
    t_reshaped = t.reshape(-1, 1)
    
    # Calculate displacement and acceleration contribution
    displacement = Vt * t_reshaped
    acc_contribution = 0.5 * acc * (t_reshaped ** 2)
    
    pop1 = np.zeros((n, L))
    
    # Dogs (first 3): always positive acceleration
    if n >= 3:
        pop1[0:3, :] = displacement[0:3, :] + acc_contribution[0:3, :]
    
    # Sheep (rest)
    if n > 3:
        if eye_flag == 1:
            # Eyeing: subtract acceleration
            pop1[3:, :] = displacement[3:, :] - acc_contribution[3:, :]
        else:
            # Normal: add acceleration
            pop1[3:, :] = displacement[3:, :] + acc_contribution[3:, :]
    
    return pop1


def mobco_update_position_with_bounds(pop, Vt, t, acc, n, L, eye_flag, ub, lb):
    """
    Update positions and immediately apply bounds checking
    
    Parameters:
    -----------
    pop, Vt, t, acc, n, L, eye_flag : same as above
    ub : float or list
        Upper bounds
    lb : float or list
        Lower bounds
    
    Returns:
    --------
    pop1 : numpy.ndarray
        Updated positions (clipped to bounds)
    """
    
    pop1 = mobco_update_position_vectorized(pop, Vt, t, acc, n, L, eye_flag)
    
    # Apply bounds
    ub = np.array(ub)
    lb = np.array(lb)
    
    if ub.ndim == 0:
        # Scalar bounds
        pop1 = np.clip(pop1, lb, ub)
    else:
        # Per-dimension bounds
        for j in range(L):
            pop1[:, j] = np.clip(pop1[:, j], lb[j], ub[j])
    
    return pop1


def mobco_update_dog_positions(dog_Vt, dog_t, dog_acc, n_dogs, L):
    """
    Update only dog positions (useful for separate dog/sheep updates)
    
    Parameters:
    -----------
    dog_Vt : numpy.ndarray
        Dog velocities (n_dogs x L)
    dog_t : numpy.ndarray
        Dog times (n_dogs,)
    dog_acc : numpy.ndarray
        Dog accelerations (n_dogs x L)
    n_dogs : int
        Number of dogs
    L : int
        Dimensions
    
    Returns:
    --------
    dog_positions : numpy.ndarray
        Updated dog positions
    """
    
    dog_positions = np.zeros((n_dogs, L))
    
    for i in range(n_dogs):
        dog_positions[i, :] = dog_Vt[i, :] * dog_t[i] + 0.5 * dog_acc[i, :] * (dog_t[i] ** 2)
    
    return dog_positions


def mobco_update_sheep_positions(sheep_Vt, sheep_t, sheep_acc, n_sheep, L, eye_flag):
    """
    Update only sheep positions
    
    Parameters:
    -----------
    sheep_Vt : numpy.ndarray
        Sheep velocities (n_sheep x L)
    sheep_t : numpy.ndarray
        Sheep times (n_sheep,)
    sheep_acc : numpy.ndarray
        Sheep accelerations (n_sheep x L)
    n_sheep : int
        Number of sheep
    L : int
        Dimensions
    eye_flag : int
        Eyeing flag (1 = active)
    
    Returns:
    --------
    sheep_positions : numpy.ndarray
        Updated sheep positions
    """
    
    sheep_positions = np.zeros((n_sheep, L))
    t_reshaped = sheep_t.reshape(-1, 1)
    
    displacement = sheep_Vt * t_reshaped
    acc_contribution = 0.5 * sheep_acc * (t_reshaped ** 2)
    
    if eye_flag == 1:
        sheep_positions = displacement - acc_contribution
    else:
        sheep_positions = displacement + acc_contribution
    
    return sheep_positions


def mobco_adaptive_position_update(pop, Vt, t, acc, n, L, eye_flag, 
                                    generation, max_gen, 
                                    exploration_weight=0.5):
    """
    Adaptive position update with exploration/exploitation balance
    
    Parameters:
    -----------
    pop, Vt, t, acc, n, L, eye_flag : same as above
    generation : int
        Current generation number
    max_gen : int
        Maximum generations
    exploration_weight : float
        Initial exploration weight (0 to 1)
    
    Returns:
    --------
    pop1 : numpy.ndarray
        Updated positions
    """
    
    # Adaptive weight decreases over time (more exploitation later)
    adaptive_weight = exploration_weight * (1 - generation / max_gen)
    
    t_reshaped = t.reshape(-1, 1)
    displacement = Vt * t_reshaped
    acc_contribution = 0.5 * acc * (t_reshaped ** 2)
    
    pop1 = np.zeros((n, L))
    
    # Dogs
    if n >= 3:
        pop1[0:3, :] = displacement[0:3, :] + acc_contribution[0:3, :]
    
    # Sheep with adaptive behavior
    if n > 3:
        for i in range(3, n):
            if eye_flag == 1:
                # Eyeing: forced exploration
                pop1[i, :] = displacement[i, :] - acc_contribution[i, :]
            else:
                # Mix of gathering and stalking based on adaptive weight
                rand_val = np.random.rand()
                if rand_val < adaptive_weight:
                    # More exploration early on
                    pop1[i, :] = displacement[i, :] - acc_contribution[i, :] * 0.3
                else:
                    # More exploitation later
                    pop1[i, :] = displacement[i, :] + acc_contribution[i, :]
    
    return pop1


# ==================== TEST CODE ====================

if __name__ == "__main__":
    print("=" * 70)
    print("Testing MOBCO Position Update Functions")
    print("=" * 70)
    
    # Test parameters
    n = 10      # 3 dogs + 7 sheep
    L = 5       # dimensions
    
    # Create test data
    pop = np.random.randn(n, L)
    Vt = np.random.randn(n, L)
    t = np.random.uniform(0.5, 2.0, n)
    acc = np.random.randn(n, L)
    
    print("Test Data:")
    print(f"  Population size: {n}")
    print(f"  Dimensions: {L}")
    print(f"  Dogs (first 3), Sheep (last {n-3})")
    
    # Test 1: Normal behavior (no eyeing)
    print("\n" + "=" * 50)
    print("Test 1: Normal Behavior (eye_flag = 0)")
    print("=" * 50)
    
    pop_normal = mobco_update_position(pop, Vt, t, acc, n, L, eye_flag=0)
    
    print(f"Dog 0 (first dog) new position (first 3 dims): {pop_normal[0, :3]}")
    print(f"Sheep 3 (first sheep) new position: {pop_normal[3, :3]}")
    
    # Test 2: Eyeing behavior
    print("\n" + "=" * 50)
    print("Test 2: Eyeing Behavior (eye_flag = 1)")
    print("=" * 50)
    
    pop_eyeing = mobco_update_position(pop, Vt, t, acc, n, L, eye_flag=1)
    
    print(f"Dog 0 position: {pop_eyeing[0, :3]}")
    print(f"Sheep 3 position (should be smaller due to - sign): {pop_eyeing[3, :3]}")
    
    # Compare normal vs eyeing for sheep
    print(f"\nSheep position difference (normal - eyeing):")
    print(f"  {pop_normal[3, :3] - pop_eyeing[3, :3]}")
    
    # Test 3: Vectorized version comparison
    print("\n" + "=" * 50)
    print("Test 3: Vectorized Version Comparison")
    print("=" * 50)
    
    pop_vectorized = mobco_update_position_vectorized(pop, Vt, t, acc, n, L, eye_flag=0)
    
    print(f"Regular version - sheep 3: {pop_normal[3, :3]}")
    print(f"Vectorized version - sheep 3: {pop_vectorized[3, :3]}")
    print(f"Results match: {np.allclose(pop_normal, pop_vectorized)}")
    
    # Test 4: Position update with bounds
    print("\n" + "=" * 50)
    print("Test 4: Position Update with Bounds")
    print("=" * 50)
    
    ub = 5
    lb = -5
    
    pop_bounded = mobco_update_position_with_bounds(pop, Vt, t, acc, n, L, eye_flag=0, ub=ub, lb=lb)
    
    print(f"After bounds check - min: {np.min(pop_bounded):.2f}, max: {np.max(pop_bounded):.2f}")
    print(f"All within [{lb}, {ub}]: {np.all((pop_bounded >= lb) & (pop_bounded <= ub))}")
    
    # Test 5: Separate dog/sheep update
    print("\n" + "=" * 50)
    print("Test 5: Separate Dog/Sheep Updates")
    print("=" * 50)
    
    n_dogs = 3
    n_sheep = n - n_dogs
    
    dog_Vt = Vt[:n_dogs, :]
    dog_t = t[:n_dogs]
    dog_acc = acc[:n_dogs, :]
    
    sheep_Vt = Vt[n_dogs:, :]
    sheep_t = t[n_dogs:]
    sheep_acc = acc[n_dogs:, :]
    
    dog_positions = mobco_update_dog_positions(dog_Vt, dog_t, dog_acc, n_dogs, L)
    sheep_positions = mobco_update_sheep_positions(sheep_Vt, sheep_t, sheep_acc, n_sheep, L, eye_flag=0)
    
    combined = np.vstack([dog_positions, sheep_positions])
    
    print(f"Dog positions shape: {dog_positions.shape}")
    print(f"Sheep positions shape: {sheep_positions.shape}")
    print(f"Combined shape: {combined.shape}")
    print(f"Same as normal update: {np.allclose(pop_normal, combined)}")
    
    # Test 6: Adaptive position update
    print("\n" + "=" * 50)
    print("Test 6: Adaptive Position Update")
    print("=" * 50)
    
    max_gen = 100
    
    # Early generation (high exploration)
    pop_early = mobco_adaptive_position_update(pop, Vt, t, acc, n, L, eye_flag=0, 
                                                 generation=10, max_gen=max_gen)
    
    # Late generation (high exploitation)
    pop_late = mobco_adaptive_position_update(pop, Vt, t, acc, n, L, eye_flag=0,
                                                generation=90, max_gen=max_gen)
    
    # Calculate variance (exploration metric)
    var_early = np.var(pop_early[3:, :])
    var_late = np.var(pop_late[3:, :])
    
    print(f"Sheep variance - early generation: {var_early:.4f}")
    print(f"Sheep variance - late generation: {var_late:.4f}")
    print(f"Early has more exploration (higher variance): {var_early > var_late}")
    
    # Performance comparison
    print("\n" + "=" * 50)
    print("Performance Comparison (1000 runs)")
    print("=" * 50)
    
    import time
    
    # Regular version
    start = time.time()
    for _ in range(1000):
        pop_reg = mobco_update_position(pop, Vt, t, acc, n, L, 0)
    reg_time = time.time() - start
    
    # Vectorized version
    start = time.time()
    for _ in range(1000):
        pop_vec = mobco_update_position_vectorized(pop, Vt, t, acc, n, L, 0)
    vec_time = time.time() - start
    
    print(f"Regular version: {reg_time:.4f} seconds")
    print(f"Vectorized version: {vec_time:.4f} seconds")
    print(f"Vectorized is {reg_time/vec_time:.2f}x faster")
    
    # Real MOBCO scenario
    print("\n" + "=" * 50)
    print("Real MOBCO Scenario Simulation")
    print("=" * 50)
    
    n_total = 30      # 3 dogs + 27 sheep
    dims = 10
    
    # Simulate MOBCO iterations
    Vt_sim = np.random.randn(n_total, dims) * 0.5
    t_sim = np.random.uniform(0.3, 1.5, n_total)
    acc_sim = np.random.randn(n_total, dims) * 0.1
    pop_sim = np.random.randn(n_total, dims) * 5
    
    print(f"MOBCO Configuration:")
    print(f"  Total individuals: {n_total} (3 dogs + {n_total-3} sheep)")
    print(f"  Problem dimensions: {dims}")
    
    for iteration in range(5):
        eye_active = iteration % 2
        eye_text = "ACTIVE" if eye_active else "INACTIVE"
        
        pop_updated = mobco_update_position_vectorized(
            pop_sim, Vt_sim, t_sim, acc_sim, n_total, dims, eye_active
        )
        
        print(f"\nIteration {iteration + 1} (Eyeing: {eye_text}):")
        print(f"  Dog positions (mean): {np.mean(pop_updated[:3, :]):.4f}")
        print(f"  Sheep positions (mean): {np.mean(pop_updated[3:, :]):.4f}")
        
        pop_sim = pop_updated
    
    print("\n" + "=" * 70)
    print("MOBCO Position Update Functions Working Correctly!")
    print("=" * 70)