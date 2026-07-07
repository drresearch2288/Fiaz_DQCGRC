import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from torch_geometric.data import Batch

"""
Continual Learning Benchmarks Module
Author: Senior AI Research Engineer
Description: Implements standard CL baselines (Experience Replay, EWC, FedAvg) 
             for comparative benchmarking against DQCGRC.
"""

class ExperienceReplay:
    def __init__(self, buffer_size=500, device='cpu'):
        """
        Implements Experience Replay (ER) for preventing catastrophic forgetting.
        Retains a small buffer of samples from previous tasks.
        """
        self.buffer_size = buffer_size
        self.device = device
        self.memory_buffer = []

    def update_buffer(self, dataset):
        """
        Randomly updates the buffer with samples from the current task.
        
        Args:
            dataset (list): List of Data objects (PyG) or Tensors from the current task.
        """
        # Randomly select candidate samples
        indices = np.random.choice(len(dataset), size=min(len(dataset), self.buffer_size), replace=False)
        candidates = [dataset[i] for i in indices]

        # FIFO / Random Replacement Strategy
        # For simplicity, we fill until full, then randomly replace
        if len(self.memory_buffer) < self.buffer_size:
            remaining_space = self.buffer_size - len(self.memory_buffer)
            self.memory_buffer.extend(candidates[:remaining_space])
            candidates = candidates[remaining_space:]
        
        # If still candidates left and buffer is full, randomly replace
        if len(candidates) > 0:
            replace_indices = np.random.choice(len(self.memory_buffer), size=len(candidates), replace=False)
            for i, idx in enumerate(replace_indices):
                self.memory_buffer[idx] = candidates[i]
                
        print(f"Memory Buffer Updated: {len(self.memory_buffer)} samples retained.")

    def get_batch(self, current_batch_data):
        """
        Mixes current task data with buffered memory data (50/50 split).
        
        Args:
            current_batch_data (Batch or list): The real-time batch from the new task.
            
        Returns:
            mixed_batch (Batch): PyG Batch object containing mixed data.
        """
        if len(self.memory_buffer) == 0:
            return current_batch_data
            
        # Determine sampling size (match current batch size or use half-half)
        batch_size = current_batch_data.num_graphs if hasattr(current_batch_data, 'num_graphs') else len(current_batch_data)
        memory_batch_size = min(len(self.memory_buffer), batch_size)
        
        # Sample from memory
        memory_indices = np.random.choice(len(self.memory_buffer), size=memory_batch_size, replace=False)
        memory_samples = [self.memory_buffer[i] for i in memory_indices]
        
        # Combine
        # Assuming current_batch_data is a PyG Batch, decompose it to list first if needed
        if hasattr(current_batch_data, 'to_data_list'):
            current_samples = current_batch_data.to_data_list()
        else:
            current_samples = list(current_batch_data)
            
        mixed_list = current_samples + memory_samples
        
        # Re-batch
        mixed_batch = Batch.from_data_list(mixed_list)
        return mixed_batch.to(self.device)


class EWCTrainer:
    def __init__(self, model, ewc_lambda=4000.0, device='cpu'):
        """
        Elastic Weight Consolidation (EWC) Trainer.
        Penalizes changes to parameters critical for previous tasks.
        
        Args:
            model (nn.Module): The neural network to train.
            ewc_lambda (float): Regularization strength.
        """
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.device = device
        
        self.fisher_matrix = {} # F_i
        self.optpar_dict = {}   # theta^*_i (Optimal params from previous task)
        
    def compute_fisher_matrix(self, dataset_loader, criterion):
        """
        Computes the diagonal Fisher Information Matrix (FIM) for the current task.
        Ideally run this after training on the task finishes.
        """
        self.model.eval()
        self.fisher_matrix = {}
        self.optpar_dict = {}
        
        # Initialize Fisher Matrix with zeros
        for name, param in self.model.named_parameters():
             if param.requires_grad:
                self.fisher_matrix[name] = torch.zeros_like(param.data)
                self.optpar_dict[name] = param.data.clone() # Save current optimal weights
                
        print("Computing Fisher Matrix for EWC...")
        
        # Iterate over data to accumulate gradients
        for batch in dataset_loader:
            batch = batch.to(self.device)
            self.model.zero_grad()
            
            # Forward pass
            # Assuming output is (B, num_classes)
            if hasattr(batch, 'x'): # PyG Batch
                 output = self.model(batch) # Adjust forward call convention as needed
                 target = batch.y
            else: # Standard Tensor
                 inputs, target = batch
                 output = self.model(inputs)
            
            # Compute loss
            loss = criterion(output, target)
            loss.backward()
            
            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    self.fisher_matrix[name] += param.grad.data ** 2
                    
        # Normalize by number of batches/samples (optional, but standard practice)
        # Here we just leave it accumulated or divide by len(dataset_loader)
        n_batches = len(dataset_loader)
        for name in self.fisher_matrix:
            self.fisher_matrix[name] /= n_batches
            
        print("EWC Fisher Matrix Computed.")

    def ewc_loss(self, current_loss):
        """
        Adds the EWC penalty to the standard cross-entropy loss.
        
        L = L_CE + (lambda/2) * sum_i F_i (theta_i - theta^*_i)^2
        """
        if not self.fisher_matrix:
            return current_loss
            
        ewc_loss = 0.0
        for name, param in self.model.named_parameters():
            if name in self.fisher_matrix:
                fisher = self.fisher_matrix[name]
                opt_param = self.optpar_dict[name]
                # EWC term
                ewc_loss += (fisher * (param - opt_param) ** 2).sum()
                
        return current_loss + (self.ewc_lambda / 2.0) * ewc_loss


class FedQAOASimulator:
    def __init__(self):
        """
        Simulates Federated Learning aggregation (FedAvg).
        Compares DQCGRC against a distributed quantum-classical baseline.
        """
        pass

    def aggregate_weights(self, global_model, client_models):
        """
        Performs Federated Averaging (FedAvg).
        
        Args:
            global_model (nn.Module): The central model to update.
            client_models (list of nn.Module): List of client models after local training.
        """
        global_dict = global_model.state_dict()
        
        # Initialize average dict with floating point zeros
        avg_dict = copy.deepcopy(global_dict)
        for key in avg_dict:
            avg_dict[key] = torch.zeros_like(avg_dict[key], dtype=torch.float32)
            
        # Sum Parameters
        n_clients = len(client_models)
        for client_model in client_models:
            client_dict = client_model.state_dict()
            for key in avg_dict:
                avg_dict[key] += client_dict[key]
                
        # Average
        for key in avg_dict:
            avg_dict[key] /= n_clients
            
        # Update Global Model
        global_model.load_state_dict(avg_dict)
        print(f"Federated Aggregation Complete (Clients: {n_clients})")
        return global_model


def calculate_metrics(acc_matrix):
    """
    Computes Average Accuracy and Backward Transfer (BWT).
    
    Args:
        acc_matrix (np.ndarray): Shape (T, T) where R_{i,j} is test accuracy 
                                 on task j after finishing training on task i.
                                 
    Returns:
        avg_acc (float): Average accuracy on all tasks seen so far (last row).
        bwt (float): Backward Transfer.
    """
    n_tasks = acc_matrix.shape[0]
    
    # Average Accuracy (after last task)
    avg_acc = np.mean(acc_matrix[-1, :])
    
    # Backward Transfer
    # BWT = 1/(T-1) * sum_{i=1}^{T-1} (R_{T,i} - R_{i,i})
    if n_tasks < 2:
        return avg_acc, 0.0
        
    bwt_sum = 0.0
    for i in range(n_tasks - 1):
        # Accuracy on task i after last task T (R_{T,i}) 
        # minus Accuracy on task i when it was first learnt (R_{i,i})
        bwt_sum += (acc_matrix[-1, i] - acc_matrix[i, i])
        
    bwt = bwt_sum / (n_tasks - 1)
    
    return avg_acc, bwt
