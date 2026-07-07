import os
import shutil
import zipfile
import requests
from tqdm import tqdm
from pathlib import Path

"""
DQCGRC Dataset Setup Script
Author: Senior Data Engineer
Description: Automates the download, extraction, and organization of PTB-XL, 
             Chapman-Shaoxing, and CinC 2021 datasets for ECG research.
"""

# Configuration
DATASETS = {
    "ptb_xl": {
        "url": "https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip",
        "target_dir": "data/raw/ptb_xl"
    },
    "cinc_2021": {
        "url": "https://physionet.org/static/published-projects/challenge-2021/will-two-do-varying-dimensions-in-electrocardiography-the-physionetcomputing-in-cardiology-challenge-2021-1.0.3.zip",
        "target_dir": "data/raw/cinc_2021"
    },
    "chapman_shaoxing": {
        "url": "https://figshare.com/ndownloader/articles/14565654/versions/1",
        "target_dir": "data/raw/chapman_shaoxing"
    }
}

PROCESSED_DIRS = ["data/processed/embeddings", "data/processed/graphs"]

def setup_directories():
    """Initializes the required directory structure."""
    print("Initializing directory structure...")
    for ds_info in DATASETS.values():
        os.makedirs(ds_info["target_dir"], exist_ok=True)
    
    for p_dir in PROCESSED_DIRS:
        os.makedirs(p_dir, exist_ok=True)
    print("Directories initialized.\n")

def download_file(url, destination):
    """Downloads a file with a progress bar."""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file, tqdm(
        desc=f"Downloading {os.path.basename(destination)}",
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

def extract_and_organize(zip_path, target_dir):
    """Extracts zip and moves contents to the specific target directory."""
    temp_extract_path = target_dir + "_temp"
    os.makedirs(temp_extract_path, exist_ok=True)
    
    print(f"Extracting {os.path.basename(zip_path)}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(temp_extract_path)
    
    # Organize: If there's a single nested folder, move contents up
    extracted_items = os.listdir(temp_extract_path)
    if len(extracted_items) == 1 and os.path.isdir(os.path.join(temp_extract_path, extracted_items[0])):
        source_dir = os.path.join(temp_extract_path, extracted_items[0])
    else:
        source_dir = temp_extract_path
        
    for item in os.listdir(source_dir):
        shutil.move(os.path.join(source_dir, item), os.path.join(target_dir, item))
    
    # Cleanup temp extraction folder
    shutil.rmtree(temp_extract_path)
    print(f"Extraction complete for {target_dir}.\n")

def main():
    setup_directories()
    
    summary = []

    for name, info in DATASETS.items():
        zip_name = f"{name}.zip"
        zip_path = os.path.join("data/raw", zip_name)
        
        try:
            download_file(info["url"], zip_path)
            extract_and_organize(zip_path, info["target_dir"])
            
            # Count files
            file_count = sum([len(files) for r, d, files in os.walk(info["target_dir"])])
            summary.append(f"- {name}: {file_count} files in {info['target_dir']}")
            
            # Remove zip
            os.remove(zip_path)
        except Exception as e:
            print(f"Error processing {name}: {e}")
            if os.path.exists(zip_path):
                os.remove(zip_path)

    print("="*50)
    print("DATASET SETUP SUMMARY")
    print("="*50)
    for line in summary:
        print(line)
    print(f"\nProcessed folders created in: {', '.join(PROCESSED_DIRS)}")
    print("="*50)

if __name__ == "__main__":
    main()
