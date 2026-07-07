import os
import numpy as np
import torch
from torch_geometric.data import Data
import scipy.io as sio
from tqdm import tqdm

"""
DQCGRC Phase 1: Topological Graph Construction
Author: Senior Research Engineer & Python Architect
Description: Converts normalized ECG signals into Graph objects (PyTorch Geometric).
             Uses Lead-to-Lead correlation to build k-NN adjacency matrices.
"""

CLEAN_SIGNAL_PATH = "data/processed/clean_signals"
GRAPH_SAVE_PATH = "data/processed/graphs"
K_NEIGHBORS = 4  # Based on config/hyperparameters.yaml

def build_knn_graph(signal, k):
    """
    Constructs a k-NN graph from 12-lead ECG signals.
    Nodes: 12 Leads
    Edges: Strongest k correlations
    """
    n_leads = signal.shape[0]
    # Compute Correlation Matrix (12x12)
    corr_matrix = np.corrcoef(signal)
    
    # Node features: Let's use basic signal stats for now (mean, std, peak-to-peak)
    # In full implementation, this could be temporal embeddings or wavelets
    node_features = []
    for i in range(n_leads):
        node_features.append([
            np.mean(signal[i]), 
            np.std(signal[i]), 
            np.max(signal[i]) - np.min(signal[i])
        ])
    x = torch.tensor(node_features, dtype=torch.float)
    
    edge_index = []
    for i in range(n_leads):
        # Get indices of top k correlations (excluding self)
        corrs = corr_matrix[i]
        # argsort gives ascending, so we take the last k+1 and exclude the last one (self)
        idx = np.argsort(corrs)[-(k+1):-1]
        for neighbor in idx:
            edge_index.append([i, neighbor])
            
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    return Data(x=x, edge_index=edge_index)

def process_dataset_to_graphs(ds_name):
    print(f"Building graphs for {ds_name}...")
    source_dir = os.path.join(CLEAN_SIGNAL_PATH, ds_name)
    target_dir = os.path.join(GRAPH_SAVE_PATH, ds_name)
    os.makedirs(target_dir, exist_ok=True)
    
    files = [f for f in os.listdir(source_dir) if f.endswith(('.npy', '.mat'))]
    
    for f in tqdm(files):
        path = os.path.join(source_dir, f)
        if f.endswith('.npy'):
            signal = np.load(path)
        else:
            mat = sio.loadmat(path)
            signal = mat['val']
            
        # Ensure 12-lead format (Leads, Time)
        if signal.shape[0] > 12: signal = signal.T
        
        graph_data = build_knn_graph(signal, K_NEIGHBORS)
        
        # Save PyTorch Geometric Data object
        save_name = f.replace('.npy', '.pt').replace('.mat', '.pt')
        torch.save(graph_data, os.path.join(target_dir, save_name))

def main():
    os.makedirs(GRAPH_SAVE_PATH, exist_ok=True)
    datasets = ["ptb_xl", "cinc_2021", "chapman_shaoxing"]
    
    for ds in datasets:
        if os.path.exists(os.path.join(CLEAN_SIGNAL_PATH, ds)):
            process_dataset_to_graphs(ds)
            
    print("\n" + "="*50)
    print(f"SUCCESS: Graphs generated in {GRAPH_SAVE_PATH}")
    print("Format: PyTorch Geometric Data objects (.pt)")
    print("="*50)

if __name__ == "__main__":
    main()
