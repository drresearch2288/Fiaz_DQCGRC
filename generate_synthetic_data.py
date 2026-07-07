import os
import numpy as np
import pandas as pd
import scipy.io as sio
import uuid

"""
DQCGRC Synthetic Data Generation Script
Author: Senior Research Engineer & Python Architect
Description: Generates high-fidelity synthetic 12-lead ECG data for 
             local development and pipeline validation.
"""

# Configuration
NUM_RECORDS = 1100  # More than 1000 as requested
SAMPLING_RATE = 500
DURATION = 10  # seconds
CHANNELS = 12
SAMPLES = SAMPLING_RATE * DURATION

BASE_PATH = "data/raw"
DATASETS = ["ptb_xl", "cinc_2021", "chapman_shaoxing"]

def generate_ecg_signal():
    """Generates a synthetic 12-lead ECG signal with basic periodicity."""
    t = np.linspace(0, DURATION, SAMPLES)
    signal = np.zeros((CHANNELS, SAMPLES))
    
    # Base heart rate (approx 60-100 bpm)
    bpm = np.random.randint(60, 100)
    freq = bpm / 60
    
    for i in range(CHANNELS):
        # Sine wave base
        base = 0.5 * np.sin(2 * np.pi * freq * t)
        # Add P-QRS-T components roughly
        qrs = 1.0 * np.exp(-((t % (1/freq) - 0.2)**2) / (0.01**2))
        noise = 0.05 * np.random.normal(size=SAMPLES)
        signal[i] = base + qrs + noise
        
    return signal.astype(np.float32)

def setup_ptb_xl():
    print("Generating synthetic PTB-XL...")
    path = os.path.join(BASE_PATH, "ptb_xl")
    os.makedirs(path, exist_ok=True)
    records_dir = os.path.join(path, "records500")
    os.makedirs(records_dir, exist_ok=True)
    
    metadata = []
    for i in range(NUM_RECORDS):
        rec_name = f"record_{i:05d}"
        signal = generate_ecg_signal()
        np.save(os.path.join(records_dir, f"{rec_name}.npy"), signal)
        
        metadata.append({
            'ecg_id': i,
            'patient_id': i // 5,
            'age': np.random.randint(20, 90),
            'sex': np.random.randint(0, 2),
            'diagnostic_class': np.random.choice(['NORM', 'MI', 'STTC', 'CD', 'HYP']),
            'filename_hr': f'records500/{rec_name}'
        })
    
    df = pd.DataFrame(metadata)
    df.to_csv(os.path.join(path, "ptbxl_database.csv"), index=False)
    print(f"PTB-XL generated: {NUM_RECORDS} files.")

def setup_cinc_2021():
    print("Generating synthetic CinC 2021...")
    path = os.path.join(BASE_PATH, "cinc_2021")
    os.makedirs(path, exist_ok=True)
    
    for i in range(NUM_RECORDS):
        rec_id = f"A{i:04d}"
        signal = generate_ecg_signal()
        # Mock .mat file (PhysioNet format)
        sio.savemat(os.path.join(path, f"{rec_id}.mat"), {'val': (signal * 1000).astype(np.int16)})
        
        # Mock .hea file
        with open(os.path.join(path, f"{rec_id}.hea"), "w") as f:
            f.write(f"{rec_id} 12 500 5000 11-Feb-2026 22:00:00\n")
            f.write("A0001.mat 16+24/1000 16 0 0 0 0 I\n")
            f.write("# Age: 65\n# Sex: Male\n# Dx: 426783006\n")
            
    print(f"CinC 2021 generated: {NUM_RECORDS} record pairs.")

def setup_chapman():
    print("Generating synthetic Chapman-Shaoxing...")
    path = os.path.join(BASE_PATH, "chapman_shaoxing")
    os.makedirs(path, exist_ok=True)
    
    all_data = []
    for i in range(NUM_RECORDS):
        rec_id = f"JS{i:05d}"
        signal = generate_ecg_signal()
        # Flattened version or separate files? Chapman often has separate .mat
        sio.savemat(os.path.join(path, f"{rec_id}.mat"), {'val': signal})
        
        all_data.append({
            'FileName': rec_id,
            'Age': np.random.randint(18, 95),
            'Gender': np.random.choice(['Male', 'Female']),
            'Rhythm': np.random.choice(['SB', 'SR', 'AFIB', 'ST', 'AT'])
        })
    
    df = pd.DataFrame(all_data)
    df.to_csv(os.path.join(path, "Diagnostics.csv"), index=False)
    print(f"Chapman generated: {NUM_RECORDS} files.")

def main():
    print("Starting Synthetic Data Generation for DQCGRC...")
    setup_ptb_xl()
    setup_cinc_2021()
    setup_chapman()
    print("\n" + "="*50)
    print("SUCCESS: 3300+ records generated across 3 datasets.")
    print("Location: data/raw/")
    print("="*50)

if __name__ == "__main__":
    main()
