import torch
from torch.utils.data import Dataset
import h5py

class COGAHDF5Dataset(Dataset):
    # 1. Update __init__ to accept the computed mean and std
    def __init__(self, h5_path, indices, age_mean, age_std):
        self.h5_path = h5_path
        self.indices = indices
        self.age_mean = age_mean
        self.age_std = age_std
        self.file = None 

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')

        actual_h5_idx = self.indices[idx]

        image = self.file['images'][actual_h5_idx]      
        age = self.file['ages'][actual_h5_idx]          
        sex = self.file['sex'][actual_h5_idx]           
        label = self.file['labels'][actual_h5_idx]      

        # 2. Use the dynamically passed statistics for this specific fold
        age_normalized = (age - self.age_mean) / self.age_std 

        x_img = torch.tensor(image, dtype=torch.float32)
        x_meta = torch.tensor([age_normalized, sex], dtype=torch.float32)
        y = torch.tensor(label, dtype=torch.float32)

        return (x_img, x_meta), y