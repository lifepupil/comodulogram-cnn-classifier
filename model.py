# model.py
import torch
import torch.nn as nn

class COGAMultiModalCNN(nn.Module):
    def __init__(self, dropout_rate=0.6):
        super(COGAMultiModalCNN, self).__init__()
        
        # --- BLOCK 1 ---
        # Input: [Batch, 1, 91, 66]
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Output: [16, 45, 33]
        )
        
        # --- BLOCK 2 ---
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Output: [32, 22, 16]
        )
        
        # --- BLOCK 3 ---
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # Output: [64, 11, 8]
        )

        # Calculate flattened dimensions: 64 channels * 11 height * 8 width = 5632
        self.flattened_size = 64 * 11 * 8
        
        # --- MULTI-MODAL CLASSIFIER ---
        # 5632 image features + 2 metadata features (Age, Sex) = 5634
        self.classifier = nn.Sequential(
            nn.Linear(self.flattened_size + 2, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            
            nn.Linear(128, 1) # Final output logit
        )

    def forward(self, image, metadata):
        # 1. Pass image through CNN blocks
        x = self.conv_block1(image)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        
        # 2. Flatten the 2D feature maps into a 1D vector
        x = x.view(x.size(0), -1) 
        
        # 3. Concatenate with clinical metadata
        combined_features = torch.cat((x, metadata), dim=1) 
        
        # 4. Pass through final densely connected layers
        out = self.classifier(combined_features) 
        return out.squeeze(1)