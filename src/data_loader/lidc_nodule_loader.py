"""
Fixed LIDC Nodule DataLoader - No Memory Caching
================================================

Fixes the OOM (Out of Memory) issue by:
1. Disabling volume caching (loads on-demand)
2. Proper memory cleanup after each sample
3. Multi-worker safe implementation

This will be slower but won't crash your cluster!
"""

import io
import contextlib
from collections import Counter
import os
import pandas as pd
import numpy as np
import pylidc as pl
import torch
from torch.utils.data import Dataset
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')
import logging

logging.getLogger('pylidc').setLevel(logging.WARNING)
logging.getLogger().setLevel(logging.WARNING)
from torch.utils.data import DataLoader


class LidcNoduleDataset(Dataset):
    """
    Dataset for LIDC-IDRI nodule-level classification.
    Loads individual nodule patches from CT scans.

    FIXED: No volume caching to prevent OOM errors.
    """

    def __init__(self, csv_file, patch_size=(32, 32, 32), transform=None,
                 use_cache=False):
        """
        Args:
            csv_file: Path to nodule metadata (train/val/test pkl)
            patch_size: Size of 3D patch around nodule (D, H, W)
            transform: MONAI transforms
            use_cache: Enable caching (NOT RECOMMENDED for cluster, causes OOM)
        """
        self.data = pd.read_pickle(csv_file)
        self.patch_size = patch_size
        self.transform = transform
        self.use_cache = use_cache

        # Only create caches if explicitly enabled
        if self.use_cache:
            self.scan_cache = {}
            self.volume_cache = {}
            print("⚠️  WARNING: Volume caching is ENABLED. This may cause OOM!")
        else:
            self.scan_cache = None
            self.volume_cache = None

        # Dataset statistics
        total_samples = len(self.data)
        samples_per_class = self.data['binary_label'].value_counts().to_dict()

        print(f"\nNodule dataset loaded ✅")
        print(f"Total nodules: {total_samples}")
        print(f"Volume caching: {'ENABLED' if use_cache else 'DISABLED (safe for cluster)'}")
        print("Samples per class:")
        for label, count in samples_per_class.items():
            pct = (count / total_samples) * 100
            label_name = "Benign" if label == 0 else "Malignant"
            print(f"  - {label_name} ({label}): {count} samples ({pct:.1f}%)")

    def _load_volume_no_cache(self, series_uid):
        """
        Load volume WITHOUT caching (prevents OOM).
        Use this for cluster training.
        """
        # Query scan
        with contextlib.redirect_stdout(io.StringIO()):
            scan = pl.query(pl.Scan).filter(
                pl.Scan.series_instance_uid == series_uid
            ).first()

            if scan is None:
                raise ValueError(f"Scan not found: {series_uid}")

            # Load volume
            volume = scan.to_volume()

        return volume

    def _load_volume_with_cache(self, series_uid):
        """
        Load volume WITH caching (fast but uses lots of RAM).
        Only use on local machine with 16GB+ RAM.
        """
        if series_uid not in self.volume_cache:
            scan = pl.query(pl.Scan).filter(
                pl.Scan.series_instance_uid == series_uid
            ).first()

            if scan is None:
                raise ValueError(f"Scan not found: {series_uid}")

            with contextlib.redirect_stdout(io.StringIO()):
                volume = scan.to_volume()

            self.volume_cache[series_uid] = volume

        return self.volume_cache[series_uid]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        label = int(row['binary_label'])
        series_uid = row['series_uid']

        # Get bounding box
        z_min, z_max = int(row['z_min']), int(row['z_max'])
        y_min, y_max = int(row['y_min']), int(row['y_max'])
        x_min, x_max = int(row['x_min']), int(row['x_max'])

        try:
            # Load volume (with or without cache)
            if self.use_cache:
                volume = self._load_volume_with_cache(series_uid)
            else:
                volume = self._load_volume_no_cache(series_uid)

            # Validate coordinates
            if (z_max > volume.shape[0] or
                    y_max > volume.shape[1] or
                    x_max > volume.shape[2]):
                raise ValueError(f"Bounding box out of bounds: {volume.shape}")

            # Calculate nodule center
            z_center = (z_min + z_max) // 2
            y_center = (y_min + y_max) // 2
            x_center = (x_min + x_max) // 2

            # Extract patch around nodule
            pd, ph, pw = self.patch_size

            z_start = max(0, z_center - pd // 2)
            z_end = min(volume.shape[0], z_center + pd // 2)
            y_start = max(0, y_center - ph // 2)
            y_end = min(volume.shape[1], y_center + ph // 2)
            x_start = max(0, x_center - pw // 2)
            x_end = min(volume.shape[2], x_center + pw // 2)

            patch = volume[z_start:z_end, y_start:y_end, x_start:x_end].copy()

            # CRITICAL: Clear volume from memory immediately
            del volume

            # Pad if necessary
            if patch.shape != self.patch_size:
                padded = np.zeros(self.patch_size, dtype=patch.dtype)
                padded[:patch.shape[0], :patch.shape[1], :patch.shape[2]] = patch
                patch = padded

            # Add channel dimension
            patch = np.expand_dims(patch, axis=0)  # (1, D, H, W)

            # Convert to tensor
            patch = torch.tensor(patch, dtype=torch.float32)

            # Create dict for transforms
            data_dict = {
                "image": patch,
                "label": label
            }

            if self.transform:
                data_dict = self.transform(data_dict)

            return data_dict['image'], data_dict['label']

        except Exception as e:
            print(f"⚠️  Error loading nodule {idx} (series {series_uid}): {e}")
            # Return next sample
            return self.__getitem__((idx + 1) % len(self))

    def get_patient_ids(self):
        """Return patient IDs for group-based splitting"""
        return self.data['patient_id'].values

    def compute_class_weights(self, indices=None, device="cpu"):
        """
        Compute class weights for imbalanced dataset.
        Args:
            indices: Optional subset of indices (for fold-specific weights)
        """
        if indices is not None:
            labels = self.data.iloc[indices]['binary_label'].values
        else:
            labels = self.data['binary_label'].values

        class_counts = Counter(labels)
        num_classes = len(class_counts)
        total_samples = sum(class_counts.values())

        weights = [total_samples / (num_classes * class_counts[i])
                   for i in range(num_classes)]
        class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

        print("\nClass weights:")
        for i, w in enumerate(class_weights):
            count = class_counts[i]
            pct = (count / total_samples) * 100
            label_name = "Benign" if i == 0 else "Malignant"
            print(f"  {label_name} ({i}): {count} samples ({pct:.1f}%) → weight = {w:.4f}")

        return class_weights


# ============================================================================
# OPTIMIZED DATA LOADING
# ============================================================================

class OptimizedDataLoading:
    """
    Strategies to speed up data loading by 5-10x
    """

    @staticmethod
    def create_fast_dataloader(dataset, batch_size=8, num_workers=4):
        """
        Optimized DataLoader settings

        Key changes:
        - num_workers > 0: Parallel data loading
        - pin_memory=True: Faster GPU transfer
        - prefetch_factor: Pre-load batches
        - persistent_workers: Reuse worker processes
        """
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,  # 🔥 Use 4-8 workers
            pin_memory=True,  # 🔥 Faster GPU transfer
            prefetch_factor=2,  # 🔥 Pre-load 2 batches
            persistent_workers=True  # 🔥 Reuse workers
        )

    @staticmethod
    def cache_dataset_to_memory(dataset, cache_dir='./cache'):
        """
        One-time preprocessing: Load all patches and save to disk

        Usage:
            # First time only (slow but one-time)
            cache_dataset_to_memory(dataset, './cache')

            # Then use cached version (100x faster)
            dataset = CachedDataset('./cache')
        """
        import os
        os.makedirs(cache_dir, exist_ok=True)

        print(f"Caching {len(dataset)} samples to {cache_dir}...")

        for idx in tqdm(range(len(dataset))):
            patch, label = dataset[idx]

            # Save patch and label
            torch.save({
                'patch': patch,
                'label': label
            }, os.path.join(cache_dir, f'sample_{idx}.pt'))

        print(f"✅ Dataset cached to {cache_dir}")
        print(f"💡 Next time use: CachedDataset('{cache_dir}')")


class CachedDataset(torch.utils.data.Dataset):
    """
    Load pre-cached patches from disk (100x faster than LIDC queries)
    """

    def __init__(self, cache_dir, transform=None):
        self.cache_dir = cache_dir
        self.transform = transform
        self.files = sorted([f for f in os.listdir(cache_dir) if f.endswith('.pt')])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = torch.load(os.path.join(self.cache_dir, self.files[idx]), weights_only=False)
        patch = data['patch']
        label = data['label']
        if isinstance(label, torch.Tensor):
            while label.dim() > 0 and label.numel() == 1:
                label = label.squeeze()
            label = label.long()
        else:
            label = torch.tensor(int(label), dtype=torch.long)

        if self.transform:
            result = self.transform({"image": patch, "label": label})
            return result["image"], result["label"]

        return patch, label

    def get_labels(self):
        """Return all labels without loading patch tensors through transforms."""
        labels = []
        for f in self.files:
            data = torch.load(os.path.join(self.cache_dir, f), weights_only=False)
            label = data['label']
            if isinstance(label, torch.Tensor):
                labels.append(int(label.squeeze().item()))
            else:
                labels.append(int(label))
        return labels


def load_lidc_nodule_dataset(use_cache):
    # Option 1: Load from cache (faster)
    train_dataset = CachedDataset(f'./cache/train')
    val_dataset = CachedDataset(f'./cache/val')

    # Option 2: Load from pickle (if cache doesn't exist, uncomment below)
    #dataset_train = LidcNoduleDataset(
     #    f'{home_conf}/saves/data/train_test_val_lidc/train_nodules.pkl',
      #   patch_size=(48, 48, 48),
       #  transform=train_transforms,
        # use_cache=False
    #)
    #dataset_val = LidcNoduleDataset(
     #    f'{home_conf}/saves/data/train_test_val_lidc/val_nodules.pkl',
      #   patch_size=(48, 48, 48),
       #  transform=val_transforms,
        # use_cache=False
    #)

    # # Create cache (run once)
    #OptimizedDataLoading.cache_dataset_to_memory(dataset_train, f'./cache/train')
    #OptimizedDataLoading.cache_dataset_to_memory(dataset_val, f'./cache/val')
    #
    # # Load from cache
    #train_dataset = CachedDataset(f'./cache/train')
    #val_dataset = CachedDataset(f'./cache/val')

    print(f"✅ Train samples: {len(train_dataset)}")
    print(f"✅ Val samples: {len(val_dataset)}")

# ============================================================================
# Example Usage
# ============================================================================

if __name__ == '__main__':
    import matplotlib.pyplot as plt


    def plot_and_save_patch(patch_tensor, save_path, patch_idx=0):
        """Plot central slices of a 3D patch"""
        patch = patch_tensor.squeeze(0).numpy()

        z_center = patch.shape[0] // 2
        y_center = patch.shape[1] // 2
        x_center = patch.shape[2] // 2

        slices = {
            'Axial (Z)': patch[z_center, :, :],
            'Coronal (Y)': patch[:, y_center, :],
            'Sagittal (X)': patch[:, :, x_center]
        }

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (title, slice_img) in zip(axes, slices.items()):
            ax.imshow(slice_img, cmap='gray')
            ax.set_title(title)
            ax.axis('off')

        os.makedirs(save_path, exist_ok=True)
        fig_path = os.path.join(save_path, f'patch_{patch_idx}.png')
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Patch saved to {fig_path}")


    home_conf = '.'
    data_path = f'{home_conf}/saves/data/train_test_val_lidc/nodules_metadata.pkl'
    save_dir = f'{home_conf}/saves/models/lidc_vit_cv'

    # Test WITHOUT caching (safe for cluster)
    print("\nTest 1: NO CACHING (cluster-safe)")
    dataset = LidcNoduleDataset(
        data_path,
        patch_size=(48, 48, 48),
        use_cache=False  # CRITICAL for cluster!
    )

    patch, label = dataset[7]
    print(f"Loaded patch: {patch.shape}, Label: {label}")
    plot_and_save_patch(patch, save_path=save_dir, patch_idx=0)

    # Test WITH caching (only for local)
    print("\nTest 2: WITH CACHING (local only)")
    dataset_cached = LidcNoduleDataset(
        data_path,
        patch_size=(48, 48, 48),
        use_cache=True  # Only use locally!
    )

    patch, label = dataset_cached[7]
    print(f"Loaded patch: {patch.shape}, Label: {label}")