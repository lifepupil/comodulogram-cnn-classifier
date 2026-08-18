import torch
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from torch.utils.data import DataLoader
from tqdm import tqdm

# Import your custom modules
from dataset import COGAHDF5Dataset
from model import COGAMultiModalCNN

# --- CONFIG ---
MANIFEST_PATH = "manifest_with_folds_alpha_gamma.pkl"
H5_PATH = "aud_comod_cnn_alpha_gamma.h5"
BATCH_SIZE = 64
WORKERS = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("Loading manifest and initializing model...")
    manifest = pd.read_pickle(MANIFEST_PATH)
    
    # We will store the dataframe slices from all 5 folds here
    all_evaluated_folds = []
    
    # Initialize a clean model
    model = COGAMultiModalCNN().to(device)
        
    for test_fold in range(5):
        print(f"\nEvaluating Fold {test_fold + 1}...")
        
        # --- NEW FIX: Calculate Age Normalization Stats for this Fold ---
        # We must use the training data from this fold to calculate the mean/std
        # so the evaluation matches the training environment perfectly.
        train_indices = manifest[manifest['fold'] != test_fold].index.values
        train_ages = manifest.loc[train_indices, 'age_this_visit'].values
        age_mean = float(np.mean(train_ages))
        age_std = float(np.std(train_ages))
        # ----------------------------------------------------------------

        # 1. Get the indices for the validation set of this fold
        val_indices = manifest[manifest['fold'] == test_fold].index.values
        
        # Pass the calculated age_mean and age_std to the Dataset
        val_dataset = COGAHDF5Dataset(H5_PATH, val_indices, age_mean, age_std)
        
        # CRITICAL: shuffle=False ensures our predictions line up 1-to-1 with the manifest
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=WORKERS)
        
        # 2. Load the best weights for this specific fold
        weight_path = f"best_model_fold_{test_fold+1}.pth"
        model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
        model.eval()
        
        fold_preds = []
        
        # 3. Run Inference
        with torch.no_grad():
            for (x_img, x_meta), _ in tqdm(val_loader, desc="Inference"):
                x_img, x_meta = x_img.to(device), x_meta.to(device)
                outputs = model(x_img, x_meta)
                probs = torch.sigmoid(outputs)
                fold_preds.extend(probs.cpu().numpy())
                
        # 4. Attach predictions to the dataframe
        val_df = manifest.loc[val_indices].copy()
        val_df['predicted_prob'] = fold_preds
        all_evaluated_folds.append(val_df)

    # Combine all evaluated epochs into one master dataframe
    full_results_df = pd.concat(all_evaluated_folds)

    print("\n" + "="*50)
    print("AGGREGATING BY VISIT (MAJORITY VOTING)")
    print("="*50)

    # Group by Subject ID and Age to identify unique visits
    # For every visit, we calculate the true label, average probability, and epoch votes
    visit_df = full_results_df.groupby(['ID', 'age_this_visit']).agg(
        true_label=('AUD_this_visit', 'first'),
        total_epochs=('predicted_prob', 'count'),
        mean_prob=('predicted_prob', 'mean'),
        positive_epochs=('predicted_prob', lambda x: (x >= 0.5).sum()) # Count epochs predicting AUD
    ).reset_index()

    # The Majority Vote: If >= 50% of epochs predict AUD, the visit is classed as AUD
    visit_df['majority_vote_pred'] = (visit_df['positive_epochs'] / visit_df['total_epochs'] >= 0.5).astype(int)

    # --- CALCULATE METRICS ---
    
    # Baseline Epoch Metrics (for comparison)
    epoch_auroc = roc_auc_score(full_results_df['AUD_this_visit'], full_results_df['predicted_prob'])
    
    # Clinical Visit-Level Metrics
    visit_auroc = roc_auc_score(visit_df['true_label'], visit_df['mean_prob'])
    visit_acc = accuracy_score(visit_df['true_label'], visit_df['majority_vote_pred'])

    print(f"\nBASELINE (Epoch-Level):")
    print(f"Total Epochs Evaluated: {len(full_results_df)}")
    print(f"Epoch-Level AUROC:      {epoch_auroc:.4f}")
    
    print(f"\nCLINICAL (Visit-Level Majority Vote):")
    print(f"Total Visits Evaluated: {len(visit_df)}")
    print(f"Visit-Level AUROC:      {visit_auroc:.4f}  <-- This is your true clinical score")
    print(f"Visit-Level Accuracy:   {visit_acc:.4f}\n")
    
    print("Classification Report (Majority Vote):")
    print(classification_report(visit_df['true_label'], visit_df['majority_vote_pred'], target_names=['Control', 'AUD']))

    # ==================================================
    # THRESHOLD VISUALIZATION (HISTOGRAM)
    # ==================================================
    import matplotlib.pyplot as plt
    
    print("\nGenerating Probability Histogram...")
    
    plt.figure(figsize=(12, 6))
    
    # Separate the probabilities by true class
    probs_control = visit_df[visit_df['true_label'] == 0]['mean_prob']
    probs_aud = visit_df[visit_df['true_label'] == 1]['mean_prob']
    
    # Plot histograms
    plt.hist(probs_control, bins=50, alpha=0.6, color='blue', label='True Controls (Healthy)')
    plt.hist(probs_aud, bins=50, alpha=0.6, color='red', label='True AUD')
    
    # Draw the current default threshold
    plt.axvline(x=0.50, color='black', linestyle='--', linewidth=2, label='Current Cutoff (0.50)')
    
    plt.title('Distribution of Model Confidences (Visit-Level Majority Vote)', fontsize=14)
    plt.xlabel('Predicted Probability of AUD', fontsize=12)
    plt.ylabel('Number of Visits', fontsize=12)
    plt.legend(loc='upper center')
    plt.grid(axis='y', alpha=0.3)
    
    # Save the figure
    plt.tight_layout()
    hist_filename = "probability_histogram.png"
    plt.savefig(hist_filename, dpi=300)
    print(f"SUCCESS: Histogram saved to your directory as '{hist_filename}'")
    
    plt.close()


if __name__ == "__main__":
    main()