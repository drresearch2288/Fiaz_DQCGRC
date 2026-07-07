import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GATv2Conv, global_mean_pool

"""
MR-GSL: Multi-Resolution Graph Scale Learning Module
Author: Senior AI Research Engineer
Description: Implements Dynamic k-NN Graph construction and GATv2 representation learning
             for Arrhythmia detection on ECG heartbeat sequences.
"""

def build_dynamic_graph(batch_heartbeats, k=5):
    """
    Constructs a batch of dynamic k-NN attention graphs from raw heartbeat sequences.
    
    Args:
        batch_heartbeats (Tensor): Shape (Batch_Size, Num_Nodes, Signal_Length) 
                                   e.g., (32, 100, 360)
        k (int): Number of neighbors for graph connectivity.

    Returns:
        Batch object (PyG): Containing stacked graphs with 720-dim node features.
    """
    batch_size, num_nodes, signal_length = batch_heartbeats.shape
    device = batch_heartbeats.device
    data_list = []

    for i in range(batch_size):
        # Extract single recording: (Num_Nodes, Signal_Length)
        recording = batch_heartbeats[i]
        
        # ---------------------------------------------------------
        # 1. Graph Construction (Dynamic k-NN via Cosine Similarity)
        # ---------------------------------------------------------
        
        # Normalize for Cosine Similarity: (A . B) / (|A|*|B|)
        # L2-normalize along signal dimension
        rec_norm = F.normalize(recording, p=2, dim=1)
        
        # Compute Similarity Matrix: (N, N)
        sim_matrix = torch.mm(rec_norm, rec_norm.t())
        
        # Exclude self-loops from neighbor selection by setting diagonal to -inf
        sim_matrix.fill_diagonal_(-float('inf'))
        
        # Find top-k neighbors
        # indices shape: (N, k)
        # values shape: (N, k) (Cosine scores as edge weights)
        edge_weights_topk, indices = torch.topk(sim_matrix, k, dim=1)
        
        # Create Edge Index
        # Flow: Neighbor (source) -> Node (target) for aggregation
        # Target nodes: [0, 0, ..., 1, 1, ..., N-1, N-1]
        target_nodes = torch.arange(num_nodes, device=device).view(-1, 1).repeat(1, k).view(-1)
        source_nodes = indices.view(-1)
        
        edge_index = torch.stack([source_nodes, target_nodes], dim=0)
        edge_attr = edge_weights_topk.view(-1, 1)  # (Edges, 1)

        # ---------------------------------------------------------
        # 2. Feature Formation (Context-Aware 720-dim Vector)
        # ---------------------------------------------------------
        
        # Gather neighbors' raw waveforms: (N, k, L)
        neighbor_waveforms = recording[indices]
        
        # Compute Average Waveform of neighbors: (N, L)
        w_avg = torch.mean(neighbor_waveforms, dim=1)
        
        # Concatenate Raw + Average Context: (N, 2*L) -> (100, 720)
        node_features = torch.cat([recording, w_avg], dim=1)
        
        # Create PyG Data Object
        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
        data_list.append(data)

    # Collate into a single Batch object for parallel GNN processing
    batch_data = Batch.from_data_list(data_list)
    return batch_data

class MR_GSL_GNN(nn.Module):
    def __init__(self, input_dim=720, hidden_dim=256, embedding_dim=128, heads=4, k_neighbors=5):
        """
        Multi-Resolution Graph Scale Learning GNN.
        
        Args:
            input_dim (int): Feature dimension (L_raw + L_context = 720).
            hidden_dim (int): Hidden layer size.
            embedding_dim (int): Final output node embedding size.
            heads (int): Number of attention heads for GATv2.
            k_neighbors (int): k for k-NN graph construction.
        """
        super(MR_GSL_GNN, self).__init__()
        self.k_neighbors = k_neighbors
        
        # Layer 1: Multi-Head Attention
        # Input: 720 -> Output: hidden_dim * heads
        self.gat1 = GATv2Conv(input_dim, hidden_dim, heads=heads, concat=True, dropout=0.2)
        
        # Layer 2: Refinement & compression
        # Input: hidden_dim * heads -> Output: embedding_dim
        self.gat2 = GATv2Conv(hidden_dim * heads, embedding_dim, heads=1, concat=False, dropout=0.2)
        
        self.activation = nn.ELU()
        
    def forward(self, batch_heartbeats):
        """
        Forward pass with On-the-Fly Graph Construction.
        
        Args:
            batch_heartbeats (Tensor): (Batch, Nodes, 360)
            
        Returns:
            node_embeddings (Tensor): (Batch * Nodes, 128)
        """
        # 1. Dynamic Graph Construction
        # Returns a PyG Batch object with .x and .edge_index
        batch_graph = build_dynamic_graph(batch_heartbeats, k=self.k_neighbors)
        
        x, edge_index, edge_attr = batch_graph.x, batch_graph.edge_index, batch_graph.edge_attr
        
        # 2. Representation Learning (GATv2)
        # Layer 1
        x = self.gat1(x, edge_index) # edge_attr could be used if GAT supports it, GATv2Conv supports edge_attr in recent versions
        x = self.activation(x)
        
        # Layer 2
        x = self.gat2(x, edge_index)
        
        # x is now (Total_Nodes, embedding_dim) -> (B*N, 128)
        return x

# Example Usage for Testing
if __name__ == "__main__":
    # Simulate data: Batch=2, Nodes=10, Length=360
    mock_data = torch.randn(2, 10, 360)
    model = MR_GSL_GNN()
    
    print("Testing MR-GSL GNN Forward Pass...")
    embeddings = model(mock_data)
    print(f"Input Shape: {mock_data.shape}")
    print(f"Output Embedding Shape: {embeddings.shape}")
    assert embeddings.shape == (20, 128), "Mismatch in output dimensions!"
    print("✅ Test Passed: MR-GSL Module is ready.")
