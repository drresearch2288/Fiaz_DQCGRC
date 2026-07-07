import os
import numpy as np
import scipy.io as sio
import pandas as pd
from tqdm import tqdm

"""
DQCGRC Phase 1: Normalization & Standardization Pipeline
Author: Senior Data Engineer
Description: Standardizes ECG signals to Zero-Mean and Unit-Variance (Z-score normalization).
             Ensures the 'Normal Distribution' property requested for the signals.
"""

RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed/clean_signals"

def normalize_signal(signal):
    """Applies Z-score normalization."""
    mean = np.mean(signal)
    std = np.std(signal)
    if std == 0:
        return signal - mean
    return (signal - mean) / std

def process_ptb_xl():
    print("Normalizing PTB-XL...")
    raw_dir = os.path.join(RAW_PATH, "ptb_xl", "records500")
    save_dir = os.path.join(PROCESSED_PATH, "ptb_xl")
    os.makedirs(save_dir, exist_ok=True)
    
    files = [f for f in os.listdir(raw_dir) if f.endswith('.npy')]
    for f in tqdm(files):
        sig = np.load(os.path.join(raw_dir, f))
        norm_sig = normalize_signal(sig)
        np.save(os.path.join(save_dir, f), norm_sig)

def process_cinc():
    print("Normalizing CinC 2021...")
    raw_dir = os.path.join(RAW_PATH, "cinc_2021")
    save_dir = os.path.join(PROCESSED_PATH, "cinc_2021")
    os.makedirs(save_dir, exist_ok=True)
    
    files = [f for f in os.listdir(raw_dir) if f.endswith('.mat')]
    for f in tqdm(files):
        mat = sio.loadmat(os.path.join(raw_dir, f))
        sig = mat['val'].astype(np.float32) / 1000.0
        norm_sig = normalize_signal(sig)
        sio.savemat(os.path.join(save_dir, f), {'val': norm_sig})

def process_chapman():
    print("Normalizing Chapman-Shaoxing...")
    raw_dir = os.path.join(RAW_PATH, "chapman_shaoxing")
    save_dir = os.path.join(PROCESSED_PATH, "chapman_shaoxing")
    os.makedirs(save_dir, exist_ok=True)
    
    files = [f for f in os.listdir(raw_dir) if f.endswith('.mat')]
    for f in tqdm(files):
        mat = sio.loadmat(os.path.join(raw_dir, f))
        sig = mat['val']
        norm_sig = normalize_signal(sig)
        sio.savemat(os.path.join(save_dir, f), {'val': norm_sig})

def main():
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    process_ptb_xl()
    process_cinc()
    process_chapman()
    print("\n" + "="*50)
    print("SUCCESS: All datasets normalized and stored in data/processed/clean_signals/")
    print("="*50)

if __name__ == "__main__":
    main()
