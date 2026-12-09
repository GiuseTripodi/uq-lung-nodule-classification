"""
NoduleMNIST3D Data Loader
Compatible with existing training pipeline
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import Dataset
import numpy as np
from medmnist import NoduleMNIST3D
from src.data_loader.lidc_nodule_loader import OptimizedDataLoading, CachedDataset
from monai.transforms import (
    Compose, ScaleIntensityd, Resized, ToTensord, RandRotate90d, RandFlipd,
    RandGaussianNoised, RandAffined, RandScaleIntensityd, RandShiftIntensityd,
    RandAdjustContrastd, RandGaussianSmoothd
)

# Enhanced augmentation transforms
train_transforms = Compose([
    ScaleIntensityd(keys=["image"]),
    Resized(keys=["image"], spatial_size=(48, 48, 48)),
    # Augmentations
    RandRotate90d(keys=["image"], prob=0.5, spatial_axes=(0, 2)),
    RandFlipd(keys=["image"], prob=0.5),
    RandAffined(keys=["image"], prob=0.3,
                rotate_range=(0.1, 0.1, 0.1),
                scale_range=(0.1, 0.1, 0.1)),
    RandGaussianNoised(keys=["image"], prob=0.3, std=0.1),
    RandGaussianSmoothd(keys=["image"], prob=0.2, sigma_x=(0.5, 1.0)),
    RandScaleIntensityd(keys=["image"], factors=0.2, prob=0.3),
    RandShiftIntensityd(keys=["image"], offsets=0.1, prob=0.3),
    RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.8, 1.2)),

    ToTensord(keys=["image", "label"]),
])

val_transforms = Compose([
    ScaleIntensityd(keys=["image"]),
    Resized(keys=["image"], spatial_size=(48, 48, 48)),
    ToTensord(keys=["image", "label"]),
])


class NoduleMNIST3DDataset(Dataset):
    """
    Wrapper for NoduleMNIST3D to match LIDC interface.
    Returns data in same format as LidcNoduleDataset.
    """

    def __init__(self, split='train', transform=None, use_cache=False):
        """
        Args:
            split: 'train', 'val', or 'test'
            transform: MONAI transforms (optional)
            use_cache: Ignored (for compatibility)
        """
        # Load NoduleMNIST3D
        self.dataset = NoduleMNIST3D(split=split, download=True)
        self.transform = transform

        print(f"✅ Loaded NoduleMNIST3D {split}: {len(self.dataset)} samples")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        """
        Returns data in LIDC-compatible format.
        """
        img, label = self.dataset[idx]

        # Convert image to tensor [C, H, W, D]
        img = torch.from_numpy(img).float()

        # Add channel dimension if needed
        if img.dim() == 3:
            img = img.unsqueeze(0)  # [H, W, D] -> [1, H, W, D]

        # ✅ CRITICAL FIX: Extract scalar label
        # NoduleMNIST3D returns labels as numpy arrays with shape (1,)
        if isinstance(label, np.ndarray):
            label = int(label.item())  # numpy array -> Python int
        else:
            label = int(label)

        # Apply transforms if provided
        if self.transform:
            # Wrap in dict for MONAI transforms
            data = {
                'image': img,
                'label': label  # Pass as int, not tensor yet
            }
            data = self.transform(data)
            img = data['image']
            label = data['label']

            # Ensure label is a scalar tensor after transforms
            if isinstance(label, torch.Tensor):
                if label.dim() > 0:
                    label = label.squeeze()
                if label.dim() == 0:
                    pass  # Already scalar, perfect
                elif label.numel() == 1:
                    label = label.item()  # Extract value

            # Convert back to tensor if it became int
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)
        else:
            # No transforms, just convert to tensor
            label = torch.tensor(label, dtype=torch.long)

        # FINAL SAFETY CHECK: Ensure label is scalar or 1D with size 1
        if isinstance(label, torch.Tensor):
            while label.dim() > 0 and label.numel() == 1:
                label = label.squeeze()

        return img, label

    def compute_class_weights(self, device='cuda'):
        """
        Compute class weights for imbalanced data.
        Compatible with LIDC interface.
        """
        labels = []
        for i in range(len(self)):
            _, label = self[i]
            # Extract int from label
            if isinstance(label, torch.Tensor):
                label_val = label.item() if label.numel() == 1 else int(label)
            else:
                label_val = int(label)
            labels.append(label_val)

        labels = np.array(labels)
        unique, counts = np.unique(labels, return_counts=True)

        # Inverse frequency weighting
        weights = len(labels) / (len(unique) * counts)
        weights = torch.tensor(weights, dtype=torch.float32).to(device)

        print(f"📊 Class distribution: {dict(zip(unique, counts))}")
        for cls, count in zip(unique, counts):
            percentage = (count / len(labels)) * 100
            print(f"   Class {cls}: {count:5d} samples ({percentage:5.2f}%)")
        print(f"📊 Class weights: {weights.cpu().numpy()}")

        return weights


# Loads mednist and define the dataloader to use
def load_mednist(use_cache):
    dataset_train = NoduleMNIST3DDataset(
        split='train',
        transform=train_transforms
    )

    dataset_val = NoduleMNIST3DDataset(
        split='val',
        transform=val_transforms
    )

    dataset_test = NoduleMNIST3DDataset(split='test', transform=val_transforms)

    print(f"✅ Train samples: {len(dataset_train)}")
    print(f"✅ Val samples: {len(dataset_val)}")

    if use_cache:
        print("\n🔥 Caching datasets to disk...")
        cache_dir_train = './cache_nodulemnist_64/train'
        cache_dir_val = './cache_nodulemnist_64/val'
        cache_dir_test = './cache_nodulemnist_64/test'

        # Cache if not exists
        if not os.path.exists(cache_dir_train):
            OptimizedDataLoading.cache_dataset_to_memory(dataset_train, cache_dir_train)
        if not os.path.exists(cache_dir_val):
            OptimizedDataLoading.cache_dataset_to_memory(dataset_val, cache_dir_val)
        if not os.path.exists(cache_dir_test):
            OptimizedDataLoading.cache_dataset_to_memory(dataset_test, cache_dir_test)

        # Load from cache
        train_dataset = CachedDataset(cache_dir_train)
        val_dataset = CachedDataset(cache_dir_val)
        test_dataset = CachedDataset(cache_dir_test)

        print(f"✅ Loaded from cache")
    else:
        train_dataset = dataset_train
        val_dataset = dataset_val
        test_dataset = dataset_test

    return train_dataset, val_dataset, test_dataset
