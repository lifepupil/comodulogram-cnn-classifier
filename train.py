# train.py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

# Import your custom modules
from dataset import COGAHDF5Dataset
from model import COGAMultiModalCNN

# --- CONFIG ---
TOY_MODE = False   # <--- SET TO FALSE BEFORE RUNNING ON CLOUD
MANIFEST_PATH = "manifest_with_folds_alpha_gamma.pkl"
H5_PATH = "aud_comod_cnn_alpha_gamma.h5"

BATCH_SIZE = 16 if TOY_MODE else 64
EPOCHS = 1 if TOY_MODE else 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3 
WORKERS = 0 if TOY_MODE else 4  # Keep 0 locally to prevent Windows crashes

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"--- STARTING TRAINING ON {device} ---")
    if TOY_MODE:
        print("!!! TOY MODE IS ACTIVE: Running a fast mini-test !!!")
        
    manifest = pd.read_pickle(MANIFEST_PATH)
    folds_to_run = 1 if TOY_MODE else 5
    
    for test_fold in range(folds_to_run):
        print(f"\n========== INITIALIZING FOLD {test_fold + 1} ==========")
        
        train_indices = manifest[manifest['fold'] != test_fold].index.values
        val_indices = manifest[manifest['fold'] == test_fold].index.values
        
        # Sub-sample heavily if in TOY_MODE to make it run in seconds
        if TOY_MODE:
            train_indices = train_indices[:BATCH_SIZE * 3]
            val_indices = val_indices[:BATCH_SIZE * 2]

        # Pos_weight fix for imbalance
        train_labels = manifest.loc[train_indices, 'AUD_this_visit'].values
        num_positives = np.sum(train_labels == 1)
        num_negatives = len(train_labels) - num_positives
        pos_weight_val = num_negatives / max(num_positives, 1) # Prevents division by zero in toy mode

        # =====================================================================
        # NEW: DYNAMIC AGE NORMALIZATION
        # 1. Get the raw age values ONLY for the training subjects in this fold
        # (Assuming the age column in your manifest is named 'age_this_visit')
        train_ages = manifest.loc[train_indices, 'age_this_visit'].values
        
        # 2. Calculate the exact statistics
        current_age_mean = np.mean(train_ages)
        current_age_std = np.std(train_ages)
        
        # Fallback just in case std is 0 (e.g., in a tiny toy mode batch)
        if current_age_std == 0:
            current_age_std = 1.0
            
        print(f"Fold {test_fold + 1} Age Stats -> Mean: {current_age_mean:.2f}, Std: {current_age_std:.2f}")

        # 3. Pass these stats into BOTH datasets to prevent data leakage
        train_dataset = COGAHDF5Dataset(H5_PATH, train_indices, current_age_mean, current_age_std)
        val_dataset = COGAHDF5Dataset(H5_PATH, val_indices, current_age_mean, current_age_std)
        # =====================================================================
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=WORKERS, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS, pin_memory=True)
        
        model = COGAMultiModalCNN().to(device)
        pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        
        best_val_auroc = 0.0

        for epoch in range(EPOCHS):
            # --- TRAINING ---
            model.train()
            train_loss = 0.0
            
            for (x_img, x_meta), y in tqdm(train_loader, desc=f"Fold {test_fold+1} Epoch {epoch+1}/{EPOCHS}"):
                x_img, x_meta, y = x_img.to(device), x_meta.to(device), y.to(device)
                
                optimizer.zero_grad()
                outputs = model(x_img, x_meta)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * x_img.size(0)
                
            train_loss /= len(train_dataset)

            # --- VALIDATION ---
            model.eval()
            val_loss = 0.0
            all_preds, all_targets = [], []
            
            with torch.no_grad():
                for (x_img, x_meta), y in val_loader:
                    x_img, x_meta, y = x_img.to(device), x_meta.to(device), y.to(device)
                    outputs = model(x_img, x_meta)
                    loss = criterion(outputs, y)
                    val_loss += loss.item() * x_img.size(0)
                    
                    all_preds.extend(torch.sigmoid(outputs).cpu().numpy())
                    all_targets.extend(y.cpu().numpy())
            
            val_loss /= len(val_dataset)
            
            # Use try-except for AUROC in case Toy Mode generates a batch with only one class
            try:
                val_auroc = roc_auc_score(all_targets, all_preds)
            except ValueError:
                val_auroc = 0.5 
                
            print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUROC: {val_auroc:.4f}")
            
            if val_auroc >= best_val_auroc:
                best_val_auroc = val_auroc
                torch.save(model.state_dict(), f"best_model_fold_{test_fold+1}.pth")
                print(f"--> Saved best model for Fold {test_fold+1}!")

if __name__ == "__main__":
    main()