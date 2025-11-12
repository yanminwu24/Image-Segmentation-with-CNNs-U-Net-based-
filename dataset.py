import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


class KneeSegDataset(Dataset):
    """
    Custom dataset for knee X-ray segmentation.
    
    Args:
        df: DataFrame containing image and mask paths
        img_col: Column name for image paths
        mask_col: Column name for mask paths (optional for test set)
        root_dir: Root directory prefix for paths
        has_mask: Whether dataset includes masks
        transform: Optional transform function
    """
    
    def __init__(self, df, img_col="xray_path", mask_col=None, 
                 root_dir="", has_mask=True, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_col = img_col
        self.mask_col = mask_col
        self.root_dir = root_dir
        self.has_mask = has_mask and (mask_col is not None)
        self.transform = transform
    
    def __len__(self):
        return len(self.df)
    
    def _read_grayscale_image(self, path):
        """Read and normalize grayscale image to [0, 1]."""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)  # Add channel dimension
        return img
    
    def _read_mask(self, path):
        """Read binary mask and convert to 0/1."""
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found: {path}")
        mask = (mask > 0).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)
        return mask
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Load image
        img_rel = str(row[self.img_col])
        img_path = os.path.join(self.root_dir, img_rel) if self.root_dir else img_rel
        image = self._read_grayscale_image(img_path)
        
        sample = {"image": torch.from_numpy(image)}
        
        # Load mask if available
        if self.has_mask:
            mask_rel = row[self.mask_col]
            if isinstance(mask_rel, str) and mask_rel.strip():
                mask_path = os.path.join(self.root_dir, mask_rel) if self.root_dir else mask_rel
                mask = self._read_mask(mask_path)
                sample["mask"] = torch.from_numpy(mask)
            else:
                h, w = image.shape[1], image.shape[2]
                sample["mask"] = torch.zeros((1, h, w), dtype=torch.float32)
        
        if self.transform is not None:
            sample = self.transform(sample)
        
        return sample
