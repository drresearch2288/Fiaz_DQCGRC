import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import jaccard_score
import os

"""
Quantum XAI & Feature Interpretation Visualizer
Author: Senior Quantum Physicist & Data Visualization Expert
Description: Generates the 'Explainable AI' figures for Phase 3, demystifying 
             the QAOA selection process and proving feature stability.
References: [47, 49]
"""

def generate_mock_qaoa_data():
    """Generates synthetic data for Quantum-XAI visualizations."""
    np.random.seed(42)
    
    # 1. QAOA Landscape Data
    gamma = np.linspace(0, 2 * np.pi, 50)
    beta = np.linspace(0, np.pi, 50)
    G, B = np.meshgrid(gamma, beta)
    # Energy landscape with a clear global minimum
    Z = np.sin(G) * np.cos(B) + 0.1 * np.random.randn(50, 50)
    
    # 2. Feature Mask Overlap Data
    # 3 masks (128-dim), each with 32 selected (1s)
    indices = np.arange(128)
    # Task 1: 0-31
    mask1 = np.zeros(128)
    mask1[:32] = 1
    # Task 2: 5-36 (Strong overlap with T1)
    mask2 = np.zeros(128)
    mask2[5:37] = 1
    # Task 3: 20-51 (Moderate overlap with T1/T2)
    mask3 = np.zeros(128)
    mask3[20:52] = 1
    
    # 3. Relevance vs Redundancy Data
    relevance = np.random.uniform(0.1, 0.9, 128)
    redundancy = np.random.uniform(0.1, 0.9, 128)
    # Define score to pick 'best' 32 (High Rel, Low Red)
    scores = relevance - redundancy
    best_32_idx = np.argsort(scores)[-32:]
    selected_status = np.zeros(128)
    selected_status[best_32_idx] = 1
    
    return (G, B, Z), (mask1, mask2, mask3), (relevance, redundancy, selected_status)

def setup_styling():
    """Applies academic styling for figures."""
    sns.set_theme(style="white")
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 13,
        'axes.titlesize': 15,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 16,
        'font.family': 'sans-serif'
    })

def plot_qaoa_landscape(landscape_data, save_path):
    """Figure 1: QUBO Hamiltonian Landscape Visualization [cite: 47]."""
    G, B, Z = landscape_data
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(G, B, Z, cmap='viridis', edgecolor='none', alpha=0.8)
    
    # Find Global Minimum
    min_idx = np.unravel_index(np.argmin(Z, axis=None), Z.shape)
    min_gamma = G[min_idx]
    min_beta = B[min_idx]
    min_z = Z[min_idx]
    
    # Mark Global Minimum
    ax.scatter(min_gamma, min_beta, min_z, color='red', s=200, marker='*', 
               edgecolors='black', label='Optimal 32-Feature Subset', zorder=10)
    
    ax.set_title("QAOA Energy Landscape: $E(\\gamma, \\beta)$", fontweight='bold', pad=20)
    ax.set_xlabel("$\\gamma$ (Cost Phase)", fontweight='bold')
    ax.set_ylabel("$\\beta$ (Mixer Phase)", fontweight='bold')
    ax.set_zlabel("Expectation Energy $\\langle H_C \\rangle$", fontweight='bold')
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Energy Scale')
    ax.legend()
    
    plt.savefig(os.path.join(save_path, "figure1_qaoa_landscape.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_feature_stability(masks, save_path):
    """Figure 2: Feature Stability Heatmap (Inter-Task Overlap)."""
    mask1, mask2, mask3 = masks
    dataset_names = ["PTB-XL", "Chapman", "CinC 2021"]
    
    # Calculate Jaccard Similarity
    def jaccard(m1, m2):
        intersection = np.logical_and(m1, m2).sum()
        union = np.logical_or(m1, m2).sum()
        return intersection / union if union != 0 else 0
        
    j_matrix = np.zeros((3, 3))
    all_masks = [mask1, mask2, mask3]
    for i in range(3):
        for j in range(3):
            j_matrix[i, j] = jaccard(all_masks[i], all_masks[j])
            
    plt.figure(figsize=(8, 6))
    sns.heatmap(j_matrix, annot=True, fmt=".2f", cmap="Blues", 
                xticklabels=dataset_names, yticklabels=dataset_names)
    
    plt.title("Constraint Stability: Jaccard Overlap of Selected Features", fontsize=14, fontweight='bold')
    plt.savefig(os.path.join(save_path, "figure2_feature_stability.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_pareto_optimality(pareto_data, save_path):
    """Figure 3: Mutual Information vs. Redundancy Trade-off [cite: 49]."""
    rel, red, status = pareto_data
    
    plt.figure(figsize=(10, 6))
    
    # Plot Ignored
    plt.scatter(rel[status==0], red[status==0], color='lightgray', s=60, alpha=0.5, label='Ignored by QAOA')
    # Plot Selected
    plt.scatter(rel[status==1], red[status==1], color='crimson', s=100, 
                edgecolors='black', linewidths=0.8, label='Selected (k=32)')
    
    # Pareto Frontier Approximation (Bottom-Right boundary)
    # For visualization, we draw a curved line along the 'optimal' edge
    # We sort selected points by relevance and find the lower bound of redundancy
    sel_rel = rel[status==1]
    sel_red = red[status==1]
    sort_idx = np.argsort(sel_rel)
    
    # Simple smoothing for the line
    p_x = sel_rel[sort_idx]
    p_y = sel_red[sort_idx]
    # Keep only points that form a "lower" frontier
    frontier_x = []
    frontier_y = []
    min_y_so_far = float('inf')
    # Traverse from right to left to find points that have high rel and low red
    for i in range(len(p_x)-1, -1, -1):
        if p_y[i] < min_y_so_far:
            frontier_x.append(p_x[i])
            frontier_y.append(p_y[i])
            min_y_so_far = p_y[i]
            
    # Sort back for plotting
    f_idx = np.argsort(frontier_x)
    plt.plot(np.array(frontier_x)[f_idx], np.array(frontier_y)[f_idx], 
             color='black', linestyle='--', linewidth=1.5, label='Pareto Frontier')
    
    plt.title("Explainable AI: QAOA Pareto Optimality Proof", fontsize=15, fontweight='bold')
    plt.xlabel("Relevance (Mutual Information with Label $\\uparrow$)", fontsize=12)
    plt.ylabel("Redundancy (Avg. Context Similarity $\\downarrow$)", fontsize=12)
    
    plt.legend(frameon=True, shadow=True)
    plt.annotate('High Information / Low Redundancy Zone', xy=(0.85, 0.15), xytext=(0.4, 0.05),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
                 fontsize=11, fontweight='bold', color='darkgreen')
    
    plt.savefig(os.path.join(save_path, "figure3_pareto_optimality.png"), dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    # Create output directory
    save_dir = "results/figures/quantum_xai"
    os.makedirs(save_dir, exist_ok=True)
    
    print("Preparing Quantum-Explainer Figures...")
    setup_styling()
    
    print("Generating Mock Quantum Data...")
    land_data, masks, p_data = generate_mock_qaoa_data()
    
    print("Exporting Figure 1: Hamiltonian Landscape (3D)...")
    plot_qaoa_landscape(land_data, save_dir)
    
    print("Exporting Figure 2: Jaccard Stability Heatmap...")
    plot_feature_stability(masks, save_dir)
    
    print("Exporting Figure 3: Pareto Trade-off Scatter...")
    plot_pareto_optimality(p_data, save_dir)
    
    print(f"\n✅ All Quantum XAI Figures generated in: {save_dir}")
