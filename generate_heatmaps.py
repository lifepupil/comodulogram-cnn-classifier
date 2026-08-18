# generate_heatmaps.py
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Import your custom modules
from dataset import COGAHDF5Dataset
from model import COGAMultiModalCNN

# --- CONFIG ---
MANIFEST_PATH = "manifest_with_folds_alpha_gamma.pkl"
H5_PATH = "aud_comod_cnn_alpha_gamma.h5"

FOLD_TO_TEST = 5  # Fold 3 had your highest AUROC (0.8064)
WEIGHT_PATH = f"best_model_fold_{FOLD_TO_TEST}.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- MULTI-MODAL WRAPPER ---
class CAMWrapper(nn.Module):
    def __init__(self, model, meta_tensor):
        super().__init__()
        self.model = model
        self.meta_tensor = meta_tensor

    def forward(self, x):
        out = self.model(x, self.meta_tensor)
        return out.unsqueeze(1) 

def main():
    print("Loading Model and Data...")
    
    # 1. Initialize the custom Micro-CNN
    base_model = COGAMultiModalCNN().to(device)
    base_model.load_state_dict(torch.load(WEIGHT_PATH, map_location=device))
    base_model.eval()

    manifest = pd.read_pickle(MANIFEST_PATH)
    val_indices = manifest[manifest['fold'] == (FOLD_TO_TEST - 1)].index.values
    
    # Calculate normalization stats for Fold 3 to ensure data matches training state
    train_indices = manifest[manifest['fold'] != (FOLD_TO_TEST - 1)].index.values
    train_ages = manifest.loc[train_indices, 'age_this_visit'].values
    age_mean = float(np.mean(train_ages))
    age_std = float(np.std(train_ages))
    
    val_dataset = COGAHDF5Dataset(H5_PATH, val_indices, age_mean, age_std)

    # Let's find a True Positive (AUD correctly predicted) to visualize
    print("Searching for a strong AUD prediction...")
    for idx in range(len(val_dataset)):
        (x_img, x_meta), y = val_dataset[idx]
        
        # Only look at actual AUD subjects
        if y.item() == 1.0:
            x_img_batch = x_img.unsqueeze(0).to(device)
            x_meta_batch = x_meta.unsqueeze(0).to(device)
            
            with torch.no_grad():
                pred_logit = base_model(x_img_batch, x_meta_batch)
                pred_prob = torch.sigmoid(pred_logit).item()
            
            # If the model is highly confident it's AUD, generate the heatmap
            if pred_prob > 0.65:
                print(f"Found AUD subject with high prediction confidence: {pred_prob:.4f}")
                generate_and_plot_cam(base_model, x_img_batch, x_meta_batch, pred_prob)
                break

def generate_and_plot_cam(base_model, x_img, x_meta, pred_prob):
    # 1. Wrap the model
    wrapped_model = CAMWrapper(base_model, x_meta)
    
    # 2. NEW TARGET: The first convolutional layer inside Block 3
    target_layers = [wrapped_model.model.conv_block3[0]]
    
    # 3. Initialize Grad-CAM
    cam = GradCAM(model=wrapped_model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(0)]
    
    # 4. Generate the heatmap
    grayscale_cam = cam(input_tensor=x_img, targets=targets)[0, :]
    
    # 5. Prepare original image for overlay
    img_original = x_img.squeeze().cpu().numpy() 
    img_rgb = np.stack((img_original,)*3, axis=-1)
    cam_image = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)
    
    # 6. Plotting with precise Alpha-Gamma axis mapping
    # Extent format: [left, right, bottom, top]
    # X-Axis: 8 Hz to 12 Hz (Alpha)
    # Y-Axis: 50 Hz to 30 Hz (Gamma - top to bottom)
    img_extent = [8.0, 12.0, 30.0, 50.0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fold_lbl = WEIGHT_PATH.split('_')[-1:][0].split('.')[0]
    im1 = axes[0].imshow(img_original, cmap='gray', extent=img_extent, aspect='auto')
    axes[0].set_title(f"Original Alpha-Gamma Crop: fold {fold_lbl}")
    axes[0].set_xlabel("Phase Frequency (Hz)")
    axes[0].set_ylabel("Amplitude Frequency (Hz)")
    
    im2 = axes[1].imshow(cam_image, extent=img_extent, aspect='auto')
    axes[1].set_title(f"Grad-CAM (AUD Prob: {pred_prob:.2f})")
    axes[1].set_xlabel("Phase Frequency (Hz)")
    axes[1].set_ylabel("Amplitude Frequency (Hz)")
    
    plt.tight_layout()
    plt.show()
    
# --- NEW CODE: Save the image directly to your folder ---
    output_filename = f"gradcam_aud_{pred_prob:.2f}.png"
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    print(f"\nSUCCESS: Heatmap image saved to your directory as '{output_filename}'")
    
    plt.close() # Free up memory

if __name__ == "__main__":
    main()