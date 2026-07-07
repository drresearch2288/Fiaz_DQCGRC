import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

"""
Proof of Model: CL Metric Analysis
Author: Senior Data Scientist & Quantum Researcher
Description: Implements the crucial metrics to quantify "Catastrophic Forgetting"
             and "Quantum Speedup" in the DQCGRC framework.
References: [23, 24, 25, 26, 38, 44, 67, 68]
"""

class CLMetricTracker:
    def __init__(self, n_tasks=3):
        """
        Tracks performance across sequential tasks.
        
        Args:
            n_tasks (int): Total number of tasks (e.g., 3: PTB-XL -> Chapman -> CinC).
        """
        # R[i, j]: Test accuracy on Task j after training on Task i
        self.R_matrix = np.zeros((n_tasks, n_tasks))
        self.random_init_acc = np.zeros(n_tasks) 
        self.n_tasks = n_tasks
        self.current_task = 0

    def update_performance(self, task_trained_idx, task_tested_idx, accuracy):
        """
        Updates the R matrix with new test results.
        
        Args:
            task_trained_idx (int): Index of the most recently trained task (0-indexed).
            task_tested_idx (int): Index of the task being tested.
            accuracy (float): Test accuracy.
        """
        self.R_matrix[task_trained_idx, task_tested_idx] = accuracy
        self.current_task = max(self.current_task, task_trained_idx + 1)

    def set_random_init(self, accuracies):
        """Sets the baseline accuracy of a random network for FWT calc."""
        self.random_init_acc = np.array(accuracies)

    def average_accuracy(self, k=None):
        """
        Computes Average Accuracy (A_k) up to task k.
        
        Equation: A_k = (1/k) * Sum_{j=1 to k} R_{k,j} [cite: 23]
        """
        if k is None: k = self.current_task
        # We look at row k-1 (since 0-indexed)
        # R_{k,j} corresponds to R[k-1, j-1]
        
        row_idx = k - 1
        # Accuracy on all tasks 0..k-1 seen so far
        avg_acc = np.mean(self.R_matrix[row_idx, :k])
        return avg_acc

    def backward_transfer(self, k=None):
        """
        Computes Backward Transfer (BWT) to measure forgetting.
        
        Equation: BWT = (1/(k-1)) * Sum_{i=1 to k-1} (R_{k,i} - R_{i,i}) [cite: 24, 68]
        """
        if k is None: k = self.current_task
        if k < 2: return 0.0 # BWT undefined for first task
        
        bwt_sum = 0.0
        row_end = k - 1 # Current state (trained up to task k)
        
        for i in range(k - 1): # For all previous tasks 0..k-2
            # Accuracy now (R_{k, i}) - Accuracy then (R_{i, i})
            current_acc = self.R_matrix[row_end, i]
            original_acc = self.R_matrix[i, i]
            bwt_sum += (current_acc - original_acc)
            
        return bwt_sum / (k - 1)

    def forward_transfer(self, k=None):
        """
        Computes Forward Transfer (FWT) to measure "Zero-Shot" capability.
        
        Equation: FWT = (1/k-1) * Sum_{i=2 to k} (R_{i-1, i} - Random_Init_i) [cite: 25]
        """
        if k is None: k = self.current_task
        if k < 2: return 0.0
        
        fwt_sum = 0.0
        # Iterate tasks 1..k-1 (representing tasks 2..k in 1-based indexing)
        for i in range(1, k):
            # Performance on task i BEFORE training on task i (i.e., after task i-1)
            zero_shot_acc = self.R_matrix[i-1, i]
            random_acc = self.random_init_acc[i]
            fwt_sum += (zero_shot_acc - random_acc)
            
        return fwt_sum / (k - 1)

class QuantumEfficiencyTracker:
    def __init__(self):
        """
        Tracks performance of the QAOA optimization process.
        """
        self.cold_start_history = []
        self.warm_start_history = []
    
    def calculate_speedup(self, cold_iters, warm_iters):
        """
        Computes Speedup Factor = Cold / Warm [cite: 26, 67].
        """
        if warm_iters == 0: return float('inf')
        return cold_iters / warm_iters

    def plot_convergence(self, cold_hist, warm_hist, save_path="results/figures/qaoa_convergence.png"):
        """
        Generates the "Quantum Warm-Start Convergence" plot [cite: 44].
        """
        plt.figure(figsize=(10, 6))
        plt.plot(cold_hist, label=f"Cold-Start (Random Init)", color='gray', linestyle='--')
        plt.plot(warm_hist, label=f"Warm-Start (Transfer)", color='royalblue', linewidth=2.5)
        
        plt.title("QAOA Optimization Convergence: Warm vs. Cold Start", fontsize=14)
        plt.xlabel("Optimization Iterations", fontsize=12)
        plt.ylabel("Cost Energy (H)", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        print(f"Convergence plot saved to {save_path}")
        plt.close()

def plot_bwt_trajectory(bwt_scores, save_path="results/figures/bwt_trajectory.png"):
    """
    Plots BWT across tasks.
    """
    tasks = range(1, len(bwt_scores) + 1)
    
    plt.figure(figsize=(8, 5))
    plt.plot(tasks, bwt_scores, marker='o', color='crimson', linewidth=2)
    plt.axhline(0, color='black', linestyle=':', alpha=0.5)
    
    plt.title("Backward Transfer (BWT) Across Tasks", fontsize=14)
    plt.xlabel("Number of Tasks Learned", fontsize=12)
    plt.ylabel("BWT Score", fontsize=12)
    plt.xticks(tasks)
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path)
    print(f"BWT trajectory saved to {save_path}")
    plt.close()

def plot_cl_matrix(R_matrix, task_names=None, save_path="results/figures/cl_matrix_heatmap.png"):
    """
    Visualizes the R matrix as a heatmap [cite: 38].
    """
    if task_names is None:
        task_names = [f"Task {i+1}" for i in range(R_matrix.shape[0])]
        
    plt.figure(figsize=(8, 6))
    sns.heatmap(R_matrix, annot=True, fmt=".2f", cmap="Blues", 
                xticklabels=task_names, yticklabels=task_names)
    
    plt.title("Continual Learning Accuracy Matrix (R)", fontsize=14)
    plt.xlabel("Test Task", fontsize=12)
    plt.ylabel("Training After Task", fontsize=12)
    plt.savefig(save_path)
    print(f"CL Matrix heatmap saved to {save_path}")
    plt.close()

# Test Block
if __name__ == "__main__":
    print("--- Testing CL Metrics Module ---")
    
    # Simulate a scenario with 3 tasks
    # Task 1: 90% | Task 2: 88%, T1->85% | Task 3: 86%, T2->84%, T1->82%
    tracker = CLMetricTracker(n_tasks=3)
    tracker.set_random_init([0.1, 0.1, 0.1])
    
    # Task 1 Done
    tracker.update_performance(0, 0, 0.90)
    
    # Task 2 Done
    tracker.update_performance(1, 0, 0.85)
    tracker.update_performance(1, 1, 0.88)
    
    # Task 3 Done
    tracker.update_performance(2, 0, 0.82)
    tracker.update_performance(2, 1, 0.84)
    tracker.update_performance(2, 2, 0.86)
    
    # Metrics
    avg_acc = tracker.average_accuracy(3)
    bwt = tracker.backward_transfer(3)
    fwt = tracker.forward_transfer(3) # Will be 0.0 because R_{i-1,i} are 0 in this mock
    
    print(f"Average Accuracy (A_3): {avg_acc:.4f}")
    print(f"Backward Transfer (BWT): {bwt:.4f}")
    # BWT = 0.5 * ((0.82 - 0.90) + (0.84 - 0.88)) = 0.5 * (-0.08 - 0.04) = -0.06
    
    assert abs(bwt - (-0.06)) < 1e-5, f"BWT Calc Error: {bwt}"
    print("✅ CL Metrics Calculation Verified.")
    
    # Plotting
    os.makedirs("results/figures", exist_ok=True)
    plot_cl_matrix(tracker.R_matrix)
