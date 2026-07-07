import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
import os

"""
Topology Visualization & Domain Shift Analysis
Author: Senior Data Visualization Expert
Description: Generates high-resolution figures for Phase 1 EDA, focusing on 
             graph topology, class imbalance trajectories, and non-stationarity.
"""

def generate_mock_data():
    """Generates synthetic ECG heartbeat embeddings and labels for 3 datasets."""
    np.random.seed(42)
    n_samples = 1000
    dim = 128
    classes = ["Normal", "AF", "PVC", "BBB"]
    
    # Dataset 1: PTB-XL (Mostly Normal)
    d1_x = np.random.normal(0, 1, (n_samples, dim))
    d1_y = np.random.choice([0, 1, 2, 3], n_samples, p=[0.7, 0.1, 0.1, 0.1])
    
    # Dataset 2: Chapman-Shaoxing (Distribution Shifted, More AF)
    d2_x = np.random.normal(1.5, 1.2, (n_samples, dim))
    d2_y = np.random.choice([0, 1, 2, 3], n_samples, p=[0.3, 0.5, 0.1, 0.1])
    
    # Dataset 3: CinC 2021 (Different Shift, More PVC/BBB)
    d3_x = np.random.normal(-1.0, 1.5, (n_samples, dim))
    d3_y = np.random.choice([0, 1, 2, 3], n_samples, p=[0.2, 0.2, 0.3, 0.3])
    
    return [d1_x, d2_x, d3_x], [d1_y, d2_y, d3_y], classes

def plot_topology_evolution(data_list, label_list, class_names, save_path):
    """Figure 1: 3-panel k-NN Graph Topology Evolution."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)
    titles = ["PTB-XL Topology", "Chapman Topology", "CinC 2021 Topology"]
    colors = sns.color_palette("husl", len(class_names))
    
    for i, (X, y) in enumerate(zip(data_list, label_list)):
        ax = axes[i]
        # Use subset for visualization clarity
        idx = np.random.choice(len(X), 100, replace=False)
        X_sub, y_sub = X[idx], y[idx]
        
        # PCA projection to 2D
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X_sub)
        
        # Build k-NN graph (k=5)
        dist_matrix = pairwise_distances(X_sub, metric='cosine')
        G = nx.Graph()
        for node_i in range(len(X_sub)):
            # Get 5 nearest neighbors (excluding self)
            nn_indices = np.argsort(dist_matrix[node_i])[1:6]
            for node_j in nn_indices:
                G.add_edge(node_i, node_j, weight=1-dist_matrix[node_i, node_j])
        
        # Layout
        pos = {node_idx: X_2d[node_idx] for node_idx in range(len(X_sub))}
        node_colors = [colors[label] for label in y_sub]
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.3, edge_color='gray')
        # Draw nodes
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=node_colors, s=50, edgecolors='w', linewidths=0.5)
        
        ax.set_title(titles[i], fontsize=14, fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        sns.despine(ax=ax, left=True, bottom=True)

    # Global legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', label=name,
                              markerfacecolor=colors[j], markersize=10) 
                       for j, name in enumerate(class_names)]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "figure1_topology_evolution.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_class_stream(label_list, class_names, save_path):
    """Figure 2: Class Imbalance Trajectory (Stream Plot)."""
    # Concatenate labels to simulate a data stream
    full_stream = np.concatenate(label_list)
    bin_size = 200
    n_bins = len(full_stream) // bin_size
    
    data = np.zeros((len(class_names), n_bins))
    for b in range(n_bins):
        batch = full_stream[b*bin_size : (b+1)*bin_size]
        for c_idx in range(len(class_names)):
            data[c_idx, b] = np.sum(batch == c_idx) / bin_size
            
    plt.figure(figsize=(12, 6))
    x = np.arange(n_bins)
    plt.stackplot(x, data, labels=class_names, alpha=0.8, colors=sns.color_palette("viridis", 4))
    
    # Mark dataset boundaries
    plt.axvline(x=1000/bin_size, color='white', linestyle='--', alpha=0.5)
    plt.axvline(x=2000/bin_size, color='white', linestyle='--', alpha=0.5)
    plt.text(2.5, 0.9, "PTB-XL", color='white', fontweight='bold')
    plt.text(7.5, 0.9, "Chapman", color='white', fontweight='bold')
    plt.text(12.5, 0.9, "CinC 2021", color='white', fontweight='bold')

    plt.title("Class Imbalance Trajectory Across Sequential Stream", fontsize=15, fontweight='bold')
    plt.xlabel("Batch Sequence (Time →)", fontsize=12)
    plt.ylabel("Proportional Distribution", fontsize=12)
    plt.legend(loc='upper right')
    plt.margins(0, 0)
    plt.savefig(os.path.join(save_path, "figure2_class_trajectory.png"), dpi=300)
    plt.close()

def plot_domain_shift_heatmap(data_list, save_path):
    """Figure 3: Non-Stationarity Heatmap (Domain Shift Matrix)."""
    dataset_names = ["PTB-XL", "Chapman", "CinC 2021"]
    centroids = [np.mean(X, axis=0).reshape(1, -1) for X in data_list]
    
    sim_matrix = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            sim_matrix[i, j] = cosine_similarity(centroids[i], centroids[j])[0, 0]
            
    plt.figure(figsize=(8, 6))
    sns.heatmap(sim_matrix, annot=True, fmt=".3f", cmap="coolwarm", 
                xticklabels=dataset_names, yticklabels=dataset_names, cbar_kws={'label': 'Cosine Similarity'})
    
    plt.title("Domain Shift Heatmap: Dataset Context Similarity", fontsize=14, fontweight='bold')
    plt.savefig(os.path.join(save_path, "figure3_domain_shift.png"), dpi=300)
    plt.close()

if __name__ == "__main__":
    # Create output directory
    fig_dir = "results/figures/topology"
    os.makedirs(fig_dir, exist_ok=True)
    
    print("Generating Mock Data...")
    X_list, Y_list, classes = generate_mock_data()
    
    print("Plotting Figure 1: Topology Evolution...")
    plot_topology_evolution(X_list, Y_list, classes, fig_dir)
    
    print("Plotting Figure 2: Class Trajectory...")
    plot_class_stream(Y_list, classes, fig_dir)
    
    print("Plotting Figure 3: Domain Shift Heatmap...")
    plot_domain_shift_heatmap(X_list, fig_dir)
    
    print(f"\n✅ All figures generated successfully in: {fig_dir}")
