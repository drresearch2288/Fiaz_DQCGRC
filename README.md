# DQCGRC: Dynamic Quantum-Classical Graph Reservoir Computing

This project implements the DQCGRC framework for Arrhythmia prediction, integrating Graph Neural Networks (GNN), Reservoir Computing, and Quantum Optimization (QAOA) within a Continual Learning paradigm.

## Project Structure Overview

- **`data/`**: Storage for raw medical datasets (PTB-XL, etc.) and processed graph embeddings.
- **`src/`**: Core implementation code.
    - `graph_construction/`: Topological modeling and k-NN graph generation for ECG signals.
    - `models/`: Hybrid MR-GSL GAT layers and Dynamic Reservoir implementations.
    - `quantum/`: QUBO formulation and Warm-start QAOA for feature optimization.
    - `continual_learning/`: Mechanisms to prevent catastrophic forgetting (EWC, Replay).
- **`experiments/`**: Research-driven scripts divided into 4 phases.
    - Phase 1: EDA & Topology analysis.
    - Phase 2: CL Dynamics (BWT/FWT tracking).
    - Phase 3: Quantum XAI & QUBO Landscape.
    - Phase 4: Benchmarking vs. State-of-the-Art (ER, EWC, DGM-GNN).
- **`results/`**: Outputs including figures (Confusion Matrices, Trajectories) and metrics (CSV logs).
- **`config/`**: Centralized hyperparameter management.

## Research Phases

1. **Phase 1**: Exploratory Data Analysis & Topology (Handling non-Euclidean graph construction).
2. **Phase 2**: Continual Learning Dynamics (Implementing Reservoir and Memory mechanisms).
3. **Phase 3**: Quantum Optimization (Q-XAI) (QAOA and QUBO feature selection).
4. **Phase 4**: Benchmarking & Validation (Comparative testing against baselines).

## Installation & Environment Setup

This project uses a dedicated virtual environment to ensure dependency isolation and reproducibility.

### 1. Initialize Virtual Environment
If not already created, initialize the environment:
```powershell
python -m venv .venv
```

### 2. Activate the Environment
**Windows (PowerShell):**
```powershell
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
.venv\Scripts\activate
```

### 3. Install Requirements
```powershell
pip install -r requirements.txt
```

## Running the Project
Always ensure the `.venv` is activated before running any scripts or notebooks.
```powershell
python src/main.py  # Example entry point
```
