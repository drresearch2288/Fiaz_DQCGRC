import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io as sio

"""
DQCGRC Phase 1: Exploratory Data Analysis (EDA)
Author: Senior Research Engineer & Python Architect
Description: Analyzes health, normalization, and distribution of the synthetic ECG datasets.
"""

# Paths
BASE_PATH = "data/processed/clean_signals"
FIG_PATH = "results/figures/processed_eda"
os.makedirs(FIG_PATH, exist_ok=True)

sns.set_theme(style="whitegrid")

def load_ptb_xl_sample():
    records_dir = os.path.join(BASE_PATH, "ptb_xl")
    files = os.listdir(records_dir)
    sample = np.load(os.path.join(records_dir, files[0]))
    return sample

def load_cinc_sample():
    path = os.path.join(BASE_PATH, "cinc_2021")
    files = [f for f in os.listdir(path) if f.endswith('.mat')]
    mat_data = sio.loadmat(os.path.join(path, files[0]))
    # Convert back to float as it was stored as int16
    return mat_data['val'].astype(np.float32) / 1000.0

def load_chapman_sample():
    path = os.path.join(BASE_PATH, "chapman_shaoxing")
    files = [f for f in os.listdir(path) if f.endswith('.mat')]
    mat_data = sio.loadmat(os.path.join(path, files[0]))
    return mat_data['val']

def plot_distributions(dataset_name, signal, save_name):
    """Generates Time-series plot and Amplitude distribution."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Time Series (Lead I)
    axes[0].plot(signal[0][:1000], color='royalblue', lw=1.5)
    axes[0].set_title(f"{dataset_name} - Time Domain Signal (Lead I)", fontsize=14)
    axes[0].set_xlabel("SAMPLES")
    axes[0].set_ylabel("AMPLITUDE")
    
    # Histogram of all leads
    flat_signal = signal.flatten()
    sns.histplot(flat_signal, bins=100, kde=True, ax=axes[1], color='crimson')
    axes[1].set_title(f"{dataset_name} - Amplitude Distribution", fontsize=14)
    axes[1].set_xlabel("AMPLITUDE")
    
    # Stats
    mean = np.mean(flat_signal)
    std = np.std(flat_signal)
    axes[1].axvline(mean, color='black', linestyle='--', label=f'Mean: {mean:.2f}')
    axes[1].text(mean, plt.ylim()[1]*0.8, f"Mean: {mean:.2f}\nStd: {std:.2f}", 
                bbox=dict(facecolor='white', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_PATH, save_name))
    print(f"Figure saved: {save_name} (Mean: {mean:.4f}, Std: {std:.4f})")
    plt.close()
    return mean, std

def main():
    print("Starting EDA for DQCGRC datasets...")
    
    datasets = {
        "PTB-XL": load_ptb_xl_sample(),
        "CinC_2021": load_cinc_sample(),
        "Chapman": load_chapman_sample()
    }
    
    stats = {}
    
    for name, signal in datasets.items():
        m, s = plot_distributions(name, signal, f"{name.lower()}_eda.png")
        stats[name] = {"mean": m, "std": s, "is_normalized": (abs(m) < 0.1 and abs(s - 1.0) < 0.1)}

    print("\n" + "="*50)
    print("EDA ANALYSIS SUMMARY")
    print("="*50)
    for name, info in stats.items():
        status = "✅ NORMALIZED" if info["is_normalized"] else "❌ NOT NORMALIZED"
        print(f"{name:12}: Mean={info['mean']:>8.4f} | Std={info['std']:>8.4f} | {status}")
    
    print("\nNext: If NOT NORMALIZED, we will run the pre-processing pipeline.")

if __name__ == "__main__":
    main()
