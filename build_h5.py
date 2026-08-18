# build_h5.py
import os
import glob
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold

# --- Config ---
# Updated to point to your new FZ-specific longitudinal metadata
META_DAT_PKL = r'C:\Users\lifep\Documents\Data\pacdat_MASTER.pkl'
IMAGE_DIR = r'E:\COGA_eec\new_pac_fz\\'
OUTPUT_H5 = "aud_comod_cnn_alpha_gamma.h5" 
OUTPUT_MANIFEST = "manifest_with_folds_alpha_gamma.pkl"

# Exact coordinates for the Alpha (8-12Hz) / Gamma (30-50Hz) region
CROP_BOX = (136, 7, 202, 98) 
MATRIX_H, MATRIX_W = CROP_BOX[3] - CROP_BOX[1], CROP_BOX[2] - CROP_BOX[0]

def main():
    print("Loading metadata...")
    # Read the new metadata. No need to filter by channel since it's already _fz
    df = pd.read_pickle(META_DAT_PKL)
    # Get rid of any row where eeg_file_name is nan
    df = df[df.eeg_file_name.notna()]
    
    # --- CRITICAL FIX: Map Sex to numeric for the HDF5 tensor ---
    # Neural networks need numbers, not 'M' or 'F' strings
    df['sex_numeric'] = df['sex'].map({'M': 0, 'F': 1})
    
    print("Mapping epoch files...")
    epoch_rows = []
    for index, row in tqdm(df.iterrows(), total=len(df)):
        base_name = row['eeg_file_name']
        
        # # Safely skip if eeg_file_name is NaN (as per your metadata dictionary rules)
        # if pd.isna(base_name):
        #     continue
            
        clean_base_name = os.path.splitext(base_name)[0]
        matching_files = glob.glob(os.path.join(IMAGE_DIR, f"FZ_{clean_base_name}_t*.jpg"))
        
        for file_path in matching_files:
            new_row = row.copy()
            new_row['jpg_filepath'] = file_path
            epoch_rows.append(new_row)

    manifest_df = pd.DataFrame(epoch_rows).reset_index(drop=True)
    total_epochs = len(manifest_df)
    print(f"Found {total_epochs} individual 30-second comodulogram epochs.")

    # --- K-FOLD SPLIT ---
    # Assuming 'composite_strat_label' was generated earlier in your EDA. 
    # If not, you can replace it with 'AUD_this_visit' temporarily, though composite is better.
    print("Assigning K-Fold groups to prevent genetic leakage...")
    manifest_df['fold'] = -1
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    # CRITICAL FIX: Changed groups from 'Family_ID' to 'fam_id' based on new metadata
    for fold, (_, val_idx) in enumerate(sgkf.split(X=manifest_df, y=manifest_df['AUD_this_visit'], groups=manifest_df['fam_id'])):
        manifest_df.loc[val_idx, 'fold'] = fold

    manifest_df.to_pickle(OUTPUT_MANIFEST)
    print(f"Saved manifest to {OUTPUT_MANIFEST}")

    # --- BUILD HDF5 DATABASE ---
    print(f"Building {OUTPUT_H5}...")
    with h5py.File(OUTPUT_H5, 'w') as h5f:
        img_ds = h5f.create_dataset('images', shape=(total_epochs, 1, MATRIX_H, MATRIX_W), dtype=np.float32)
        age_ds = h5f.create_dataset('ages', shape=(total_epochs,), dtype=np.float32)
        sex_ds = h5f.create_dataset('sex', shape=(total_epochs,), dtype=np.float32)
        label_ds = h5f.create_dataset('labels', shape=(total_epochs,), dtype=np.float32)
        
        # CRITICAL FIX: Changed ID column from 'subject_ids' string logic to robust ID
        id_ds = h5f.create_dataset('subject_ids', shape=(total_epochs,), dtype=h5py.string_dtype(encoding='utf-8'))
        
        for idx, row in tqdm(manifest_df.iterrows(), total=total_epochs):
            # 1. Image Data (using the Alpha-Gamma Crop Box)
            img = Image.open(row['jpg_filepath']).convert('L').crop(CROP_BOX)
            img_ds[idx] = np.array(img, dtype=np.float32) / 255.0  # Scale 0-1
            
            # 2. Metadata & Labels (Mapped to the exact column names in your dictionary)
            age_ds[idx] = row['age_this_visit']
            sex_ds[idx] = row['sex_numeric']
            label_ds[idx] = row['AUD_this_visit'] 
            id_ds[idx] = str(row['ID']) 

    print("HDF5 Build Complete!")

if __name__ == "__main__":
    main()