"""
Multi-Objective Border Collie Optimization (MOBCO) Algorithm
Main script for multi-objective optimization with visualization
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mobco_function_details import mobco_func_details
from mobco_generate import mobco_generate
from mobco_fitness import mobco_fitness
from mobco_herding import mobco_herding
from mobco_velocity import mobco_update_velocity
from mobco_position import mobco_update_position
from mobco_check import mobco_check
from mobco_nondominated_sort import fast_non_dominated_sort, crowding_distance, dominates


def mobco(fname='zdt1', n=30, gen=200, n_obj=2, archive_size=100, verbose=True, visualize=True):
    """
    Multi-Objective Border Collie Optimization (MOBCO)
    
    Parameters:
    -----------
    fname : str
        Multi-objective function name
    n : int
        Population size
    gen : int
        Maximum number of generations
    n_obj : int
        Number of objective functions (2 or 3)
    archive_size : int
        Maximum size of external archive
    verbose : bool
        Print progress if True
    visualize : bool
        Show plots if True
    
    Returns:
    --------
    archive : numpy.ndarray
        Pareto front solutions
    archive_fitness : numpy.ndarray
        Fitness values of Pareto front
    history : list
        History of Pareto fronts over generations
    """
    
    # Get function details
    fobj, lb, ub, dim = mobco_func_details(fname, n_obj)
    
    if verbose:
        print("=" * 70)
        print("Multi-Objective Border Collie Optimization (MOBCO)")
        print("=" * 70)
        print(f"Function: {fname}")
        print(f"Objectives: {n_obj}")
        print(f"Population: {n} (3 dogs + {n-3} sheep)")
        print(f"Dimensions: {dim}")
        print(f"Generations: {gen}")
        print("=" * 70)
    
    # Initialize population
    population, acc = mobco_generate(n, dim, ub, lb)
    Vt = np.zeros((n, dim))           # Velocities
    t = np.random.rand(n)              # Time
    k_counter = 0                      # Eyeing counter
    
    # External archive for non-dominated solutions
    archive = []
    archive_fitness = []
    history = []
    
    # Store Pareto fronts for visualization
    pareto_history = []
    hv_history = []
    
    for g in range(gen):
        # Calculate fitness for all individuals
        fitness_values = mobco_fitness(population, n, dim, fobj, n_obj)
        
        # Non-dominated sorting on current population
        fronts = fast_non_dominated_sort(fitness_values)
        
        # Calculate crowding distance for each front
        for front in fronts:
            crowding_distance(fitness_values, front)
        
        # Update archive with current population
        all_solutions = np.vstack([archive, population]) if len(archive) > 0 else population
        all_fitness = np.vstack([archive_fitness, fitness_values]) if len(archive_fitness) > 0 else fitness_values
        
        # Non-dominated sorting on combined set
        combined_fronts = fast_non_dominated_sort(all_fitness)
        
        # Build new archive from Pareto fronts
        new_archive = []
        new_archive_fitness = []
        for front in combined_fronts:
            for idx in front:
                if len(new_archive) < archive_size:
                    new_archive.append(all_solutions[idx])
                    new_archive_fitness.append(all_fitness[idx])
                else:
                    break
            if len(new_archive) >= archive_size:
                break
        
        archive = np.array(new_archive)
        archive_fitness = np.array(new_archive_fitness)
        
        # Store for visualization
        if g % 10 == 0 or g == gen - 1:
            pareto_history.append({
                'gen': g,
                'fitness': archive_fitness.copy(),
                'size': len(archive)
            })
            
            # Calculate hypervolume for 2 objectives
            if n_obj == 2 and len(archive_fitness) > 0:
                hv = calculate_hypervolume(archive_fitness)
                hv_history.append(hv)
        
        # Check eyeing condition
        eye = 0
        if g > 0 and len(hv_history) > 1:
            if hv_history[-1] <= hv_history[-2]:
                k_counter += 1
                if k_counter >= 5:
                    eye = 1
                    k_counter = 0
            else:
                k_counter = 0
        
        # Herding: sort by Pareto rank and crowding distance
        population, Vt, fitness_values, acc, t = mobco_herding(
            population, Vt, fitness_values, n, dim, acc, t
        )
        
        # Select dogs (best 3 individuals)
        lead_dog_idx = 0
        left_dog_idx = 1
        right_dog_idx = 2
        
        # Update velocities, accelerations, times
        Vt, acc, t, gathered_idx, stalked_idx = mobco_update_velocity(
            Vt, n, dim, acc, t, population, fitness_values, eye, 
            lead_dog_idx, left_dog_idx, right_dog_idx
        )
        
        # Update positions
        population = mobco_update_position(population, Vt, t, acc, n, dim, eye)
        
        # Check bounds
        population, acc, t, Vt = mobco_check(population, n, dim, ub, lb, acc, Vt, t)
        
        if verbose and (g % 20 == 0 or g == gen - 1):
            hv_str = f", HV = {hv_history[-1]:.4f}" if len(hv_history) > 0 else ""
            print(f"Gen {g+1:4d}/{gen}: Archive size = {len(archive)}, Pareto fronts = {len(combined_fronts)}{hv_str}")
    
    # Visualize results
    if visualize and n_obj == 2:
        plot_pareto_front(archive_fitness, fname, hv_history, pareto_history)
    elif visualize and n_obj == 3:
        plot_pareto_front_3d(archive_fitness, fname, hv_history)
    
    if verbose:
        print("\n" + "=" * 70)
        print(f"MOBCO Completed! Pareto front has {len(archive)} solutions")
        if len(hv_history) > 0:
            print(f"Final Hypervolume: {hv_history[-1]:.6f}")
        print("=" * 70)
    
    return archive, archive_fitness, history


def calculate_hypervolume(fitness_points, reference_point=None):
    """
    Calculate hypervolume indicator for 2 objectives
    
    Parameters:
    -----------
    fitness_points : numpy.ndarray
        Array of fitness values (minimization)
    reference_point : numpy.ndarray
        Reference point (default: max of each objective + 0.1)
    
    Returns:
    --------
    hv : float
        Hypervolume value
    """
    if len(fitness_points) == 0:
        return 0
    
    # Sort by first objective
    sorted_points = fitness_points[np.argsort(fitness_points[:, 0])]
    
    if reference_point is None:
        reference_point = np.max(sorted_points, axis=0) + 0.1
    
    hv = 0
    for i in range(len(sorted_points)):
        if i == 0:
            width = abs(sorted_points[i, 0] - reference_point[0])
            height = abs(sorted_points[i, 1] - reference_point[1])
            hv = width * height
        else:
            width = abs(sorted_points[i, 0] - sorted_points[i-1, 0])
            height = abs(sorted_points[i, 1] - reference_point[1])
            hv += width * height
    
    return abs(hv)


def plot_pareto_front(archive_fitness, fname, hv_history, pareto_history):
    """
    Plot Pareto front and convergence
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Final Pareto Front
    ax1 = axes[0, 0]
    if len(archive_fitness) > 0:
        ax1.scatter(archive_fitness[:, 0], archive_fitness[:, 1], 
                    c='blue', s=50, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax1.set_xlabel('Objective 1 (f₁)', fontsize=12)
        ax1.set_ylabel('Objective 2 (f₂)', fontsize=12)
        ax1.set_title(f'Pareto Front - {fname.upper()}\n({len(archive_fitness)} solutions)', fontsize=14)
        ax1.grid(True, alpha=0.3)
        
        # Add reference point
        ref_point = np.max(archive_fitness, axis=0) + 0.1
        ax1.scatter(ref_point[0], ref_point[1], c='red', s=100, marker='*', 
                    label=f'Reference Point\nHV = {calculate_hypervolume(archive_fitness):.4f}')
        ax1.legend()
    
    # Plot 2: Hypervolume Convergence
    ax2 = axes[0, 1]
    if len(hv_history) > 0:
        generations = np.arange(0, len(hv_history) * 10, 10)
        if len(generations) != len(hv_history):
            generations = np.linspace(0, len(hv_history) * 10, len(hv_history))
        
        ax2.plot(generations, hv_history, 'b-', linewidth=2, marker='o', markersize=4)
        ax2.set_xlabel('Generation', fontsize=12)
        ax2.set_ylabel('Hypervolume', fontsize=12)
        ax2.set_title('Hypervolume Convergence', fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.fill_between(generations, hv_history, alpha=0.3)
    
    # Plot 3: Pareto Front Evolution
    ax3 = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(pareto_history)))
    for i, hist in enumerate(pareto_history):
        if len(hist['fitness']) > 0:
            alpha = 0.3 if i < len(pareto_history) - 1 else 0.8
            size = 20 if i < len(pareto_history) - 1 else 50
            ax3.scatter(hist['fitness'][:, 0], hist['fitness'][:, 1], 
                       c=[colors[i]], s=size, alpha=alpha, 
                       label=f"Gen {hist['gen']}" if i % max(1, len(pareto_history)//5) == 0 or i == len(pareto_history)-1 else "")
    
    ax3.set_xlabel('Objective 1 (f₁)', fontsize=12)
    ax3.set_ylabel('Objective 2 (f₂)', fontsize=12)
    ax3.set_title('Pareto Front Evolution', fontsize=14)
    ax3.legend(loc='best', fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Archive Size Over Time
    ax4 = axes[1, 1]
    gen_list = [h['gen'] for h in pareto_history]
    size_list = [h['size'] for h in pareto_history]
    ax4.bar(gen_list, size_list, width=5, color='green', alpha=0.7, edgecolor='black')
    ax4.set_xlabel('Generation', fontsize=12)
    ax4.set_ylabel('Archive Size', fontsize=12)
    ax4.set_title('Pareto Front Size Evolution', fontsize=14)
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(f'mobco_{fname}_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n Plot saved as 'mobco_{fname}_results.png'")


def plot_pareto_front_3d(archive_fitness, fname, hv_history):
    """
    Plot 3D Pareto front for 3-objective problems
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(15, 5))
    
    # 3D Pareto Front
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    if len(archive_fitness) > 0:
        ax1.scatter(archive_fitness[:, 0], archive_fitness[:, 1], archive_fitness[:, 2],
                   c='blue', s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
        ax1.set_xlabel('Objective 1', fontsize=10)
        ax1.set_ylabel('Objective 2', fontsize=10)
        ax1.set_zlabel('Objective 3', fontsize=10)
        ax1.set_title(f'3D Pareto Front - {fname.upper()}\n({len(archive_fitness)} solutions)', fontsize=12)
    
    # Hypervolume Convergence
    ax2 = fig.add_subplot(1, 2, 2)
    if len(hv_history) > 0:
        generations = np.arange(0, len(hv_history) * 10, 10)
        if len(generations) != len(hv_history):
            generations = np.linspace(0, len(hv_history) * 10, len(hv_history))
        
        ax2.plot(generations, hv_history, 'b-', linewidth=2, marker='o', markersize=4)
        ax2.set_xlabel('Generation', fontsize=12)
        ax2.set_ylabel('Hypervolume', fontsize=12)
        ax2.set_title('Hypervolume Convergence', fontsize=14)
        ax2.grid(True, alpha=0.3)
        ax2.fill_between(generations, hv_history, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'mobco_{fname}_3d_results.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n 3D Plot saved as 'mobco_{fname}_3d_results.png'")


def plot_comparison(results_dict):
    """
    Compare MOBCO results across different functions
    
    Parameters:
    -----------
    results_dict : dict
        Dictionary with function names as keys and archive_fitness as values
    """
    fig, axes = plt.subplots(1, len(results_dict), figsize=(5 * len(results_dict), 5))
    
    if len(results_dict) == 1:
        axes = [axes]
    
    for idx, (fname, archive_fitness) in enumerate(results_dict.items()):
        ax = axes[idx]
        if len(archive_fitness) > 0:
            ax.scatter(archive_fitness[:, 0], archive_fitness[:, 1], 
                      c='blue', s=30, alpha=0.7, edgecolors='black', linewidth=0.5)
            ax.set_xlabel('Objective 1 (f₁)', fontsize=11)
            ax.set_ylabel('Objective 2 (f₂)', fontsize=11)
            ax.set_title(f'{fname.upper()}\n({len(archive_fitness)} solutions)', fontsize=12)
            ax.grid(True, alpha=0.3)
    
    plt.suptitle('MOBCO Performance on Different Test Functions', fontsize=14)
    plt.tight_layout()
    plt.savefig('mobco_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n Comparison plot saved as 'mobco_comparison.png'")


def run_mobco_multiple(fname='zdt1', n=30, gen=200, runs=10, n_obj=2, verbose=True):
    """
    Run MOBCO multiple times for statistical analysis
    """
    all_hypervolumes = []
    all_archive_sizes = []
    all_pareto_fronts = []
    
    print("=" * 70)
    print(f"Running MOBCO on {fname} for {runs} runs")
    print("=" * 70)
    
    for run in range(runs):
        if verbose:
            print(f"\nRun {run + 1}/{runs}")
        
        archive, archive_fitness, history = mobco(
            fname=fname, n=n, gen=gen, n_obj=n_obj, verbose=False, visualize=False
        )
        
        hv = calculate_hypervolume(archive_fitness) if len(archive_fitness) > 0 else 0
        all_hypervolumes.append(hv)
        all_archive_sizes.append(len(archive))
        all_pareto_fronts.append(archive_fitness)
    
    results = {
        'function': fname,
        'runs': runs,
        'mean_hypervolume': np.mean(all_hypervolumes),
        'std_hypervolume': np.std(all_hypervolumes),
        'best_hypervolume': np.max(all_hypervolumes),
        'worst_hypervolume': np.min(all_hypervolumes),
        'mean_archive_size': np.mean(all_archive_sizes),
        'all_hypervolumes': all_hypervolumes,
        'all_pareto_fronts': all_pareto_fronts
    }
    
    if verbose:
        print("\n" + "=" * 70)
        print("Statistical Summary")
        print("=" * 70)
        print(f"Mean Hypervolume: {results['mean_hypervolume']:.6f} ± {results['std_hypervolume']:.6f}")
        print(f"Best Hypervolume: {results['best_hypervolume']:.6f}")
        print(f"Worst Hypervolume: {results['worst_hypervolume']:.6f}")
        print(f"Mean Archive Size: {results['mean_archive_size']:.1f}")
        print("=" * 70)
    
    # Plot multiple runs comparison
    plot_multiple_runs(all_pareto_fronts, fname)
    
    return results


def plot_multiple_runs(all_pareto_fronts, fname):
    """
    Plot Pareto fronts from multiple runs
    """
    plt.figure(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(all_pareto_fronts)))
    
    for i, pareto in enumerate(all_pareto_fronts):
        if len(pareto) > 0:
            plt.scatter(pareto[:, 0], pareto[:, 1], 
                       c=[colors[i]], s=20, alpha=0.5, 
                       label=f'Run {i+1}' if i < 5 else "")
    
    plt.xlabel('Objective 1 (f₁)', fontsize=12)
    plt.ylabel('Objective 2 (f₂)', fontsize=12)
    plt.title(f'MOBCO Multiple Runs - {fname.upper()}\n({len(all_pareto_fronts)} runs)', fontsize=14)
    plt.legend(loc='best', fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.savefig(f'mobco_{fname}_multiple_runs.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\n Multiple runs plot saved as 'mobco_{fname}_multiple_runs.png'")


if __name__ == "__main__":
    print("=" * 70)
    print("Multi-Objective Border Collie Optimization (MOBCO)")
    print("With Visualization")
    print("=" * 70)
    
    # Test 1: ZDT1 (Convex Pareto Front)
    print("TEST 1: ZDT1 Function (Convex Pareto Front)")
    
    archive1, fitness1, hist1 = mobco(fname='zdt1', n=30, gen=100, n_obj=2, verbose=True, visualize=True)
    
    # Test 2: ZDT2 (Non-convex Pareto Front)
    print("TEST 2: ZDT2 Function (Non-convex Pareto Front)")
    
    archive2, fitness2, hist2 = mobco(fname='zdt2', n=30, gen=100, n_obj=2, verbose=True, visualize=True)
    
    # Test 3: ZDT3 (Disconnected Pareto Front)
    print("TEST 3: ZDT3 Function (Disconnected Pareto Front)")
    
    archive3, fitness3, hist3 = mobco(fname='zdt3', n=30, gen=100, n_obj=2, verbose=True, visualize=True)
    
    # Test 4: Comparison across functions
    print("Comparison Across Functions")
    
    results_dict = {
        'zdt1': fitness1,
        'zdt2': fitness2,
        'zdt3': fitness3
    }
    plot_comparison(results_dict)
    
    # Test 5: Multiple runs statistical analysis
    print("Statistical Analysis (10 runs)")
    
    results = run_mobco_multiple(fname='zdt1', n=30, gen=100, runs=10, n_obj=2, verbose=True)
    
    print("\n" + "=" * 70)
    print(" MOBCO with Visualization Completed Successfully!")
    print("=" * 70)
    print("\nGenerated Plots:")
    print("   mobco_zdt1_results.png - Pareto front and convergence")
    print("   mobco_zdt2_results.png - Pareto front and convergence")
    print("   mobco_zdt3_results.png - Pareto front and convergence")
    print("   mobco_comparison.png - Comparison across functions")
    print("   mobco_zdt1_multiple_runs.png - Multiple runs statistical analysis")
    print("=" * 70)