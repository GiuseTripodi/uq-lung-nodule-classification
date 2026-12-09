"""Core training logic — YAML-driven, no AdaptiveTrainingConfig dependency.

Entry point (CLI):  python -m src.train --model <M> --dataset <D> --mode <MODE>
Library interface:  from src.train import MODEL_REGISTRY, train_model_with_mode
"""

import argparse
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import warnings
warnings.filterwarnings('ignore')

from src.models.DenseNet121_BNN import DenseNet121_BNN
from src.models.DenseNet169_BNN import DenseNet169_BNN
from src.models.ResNet18 import ResNet18_3D
from src.models.ResNet18_BNN_3D import ResNet18_BNN_3D
from src.models.ResNet50 import ResNet50_3D
from src.models.ResNet50_BNN_3D import ResNet50_BNN_3D
from src.models.EfficientNet3D_BNN import EfficientNet3D_BNN
from src.models.DenseNet121_3D import DenseNet121_3D
from src.models.ViT3D_BNN import ViT3D_BNN
from src.models.SwinViT3D_BNN import SwinViT3D_BNN

from src.losses.EvidentialLoss import EvidentialLoss
from src.losses.FocalLoss import FocalLoss
from src.losses.CalibrationAwareLoss import CalibrationAwareFocalLoss

from src.trainer.EfficientUncertaintyTrainer import EfficientUncertaintyTrainer
from src.trainer.EvidentialUncertaintyTrainer import EvidentialTrainer
from src.trainer.Trainer import SimpleTrainer

from src.support_functions import compute_class_weights_from_dataset
from src.utils.plotting_utils import plot_training_curves

# ============================================================================
# MODEL REGISTRY
# ============================================================================

MODEL_REGISTRY = {
    'DenseNet121_BNN': DenseNet121_BNN,
    'DenseNet169_BNN': DenseNet169_BNN,
    'ResNet18_BNN_3D': ResNet18_BNN_3D,
    'ResNet50_BNN_3D': ResNet50_BNN_3D,
    'ResNet18_3D': ResNet18_3D,
    'ResNet50_3D': ResNet50_3D,
    'EfficientNet3D_BNN': EfficientNet3D_BNN,
    'DenseNet121_3D': DenseNet121_3D,
    'ViT3D_BNN': ViT3D_BNN,
    'SwinViT3D_BNN': SwinViT3D_BNN,
}

# ============================================================================
# MODE HELPERS
# ============================================================================

def get_trainer_for_mode(mode, model, train_loader, val_loader, device,
                         early_stopping_patience, early_stopping_min_delta, verbose=True):
    """Return the appropriate trainer for the given mode string."""
    if mode in ("baseline", "static_weights", "calibration_aware"):
        return SimpleTrainer(
            model, train_loader, val_loader, device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            verbose=verbose,
        )
    if mode == "mc_dropout":
        return EfficientUncertaintyTrainer(
            model, train_loader, val_loader, device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            verbose=verbose,
        )
    if mode == "evidential":
        return EvidentialTrainer(
            model, train_loader, val_loader, device,
            early_stopping_patience=early_stopping_patience,
            early_stopping_min_delta=early_stopping_min_delta,
            verbose=verbose,
        )
    raise ValueError(f"Unknown training mode: '{mode}'")


def get_criterion_for_mode(mode, num_classes, training_params, class_weights=None,
                           use_focal_loss=True, annealing_step=None):
    """Return the loss criterion for the given mode string."""
    if mode == "baseline":
        if use_focal_loss:
            return FocalLoss(gamma=2.0, alpha=0.25, reduction='mean')
        return nn.CrossEntropyLoss(reduction='mean')
    if mode == "static_weights":
        return nn.CrossEntropyLoss(class_weights, reduction='mean')
    if mode == "mc_dropout":
        if use_focal_loss:
            return FocalLoss(gamma=2.0, alpha=0.25, reduction='none')
        return nn.CrossEntropyLoss(reduction='none')
    if mode == "evidential":
        return EvidentialLoss(
            num_classes=num_classes,
            lambda_reg=training_params.get("lambda_reg"),
            annealing_step=annealing_step,
        )
    if mode == "calibration_aware":
        return CalibrationAwareFocalLoss(
            alpha=0.25,
            gamma=2.0,
            lambda_cal=training_params.get("lambda_cal", 0.05),
            n_bins=training_params.get("ece_bins", 15),
            sigma=training_params.get("ece_sigma", 0.05),
        )
    raise ValueError(f"Unknown training mode: '{mode}'")


def _safe_collate(batch):
    images = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    if labels.dim() > 1:
        labels = labels.squeeze()
    return images, labels

# ============================================================================
# CORE TRAINING FUNCTION
# ============================================================================

def train_model_with_mode(
    model_class,
    mode: str,
    training_params: dict,
    train_dataset,
    val_dataset,
    num_classes: int = 2,
    num_epochs: int = 300,
    batch_size: int = 16,
    device: str = 'cuda',
    save_dir: str = './saves/models',
    use_amp: bool = True,
    num_workers: int = 4,
    early_stopping_patience: int = 25,
    early_stopping_min_delta: float = 0.0005,
    gamma: float = 2.0,
    w_min: float = 0.7,
    w_max: float = 1.5,
    verbose: bool = True,
):
    """Train a single model with a training mode driven entirely by the YAML config.

    Args:
        model_class: Model class to instantiate.
        mode: Training mode string ('baseline', 'mc_dropout', 'evidential',
              'static_weights', 'calibration_aware').
        training_params: Dict produced by get_training_params() containing lr,
                         dropout_rate, weight_decay, use_evidential, etc.
        train_dataset / val_dataset: PyTorch datasets.
        num_classes: Number of output classes.
        num_epochs: Maximum training epochs.
        batch_size: Batch size.
        device: 'cuda' or 'cpu'.
        save_dir: Directory to write model checkpoints and curves.
        use_amp: Enable automatic mixed precision.
        num_workers: DataLoader worker count.
        early_stopping_patience / early_stopping_min_delta: Early-stopping config.
        gamma, w_min, w_max: Passed to trainer.train_epoch_optimized().

    Returns:
        (model, history, training_info)
    """
    model_name = model_class.__name__
    run_save_dir = os.path.join(save_dir, f"{model_name}_{mode}")
    os.makedirs(run_save_dir, exist_ok=True)

    if verbose:
        print("\n" + "=" * 80)
        print(f"TRAINING: {model_name}  |  mode={mode}")
        print(f"  lr={training_params['lr']:.6f}  dropout={training_params['dropout_rate']}  "
              f"weight_decay={training_params['weight_decay']}  grad_clip={training_params['grad_clip_norm']}")
        if training_params.get("lambda_reg") is not None:
            print(f"  lambda_reg={training_params['lambda_reg']}  "
                  f"warmup={training_params.get('warmup_epochs', 0)}")
        print("=" * 80)

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, collate_fn=_safe_collate,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, collate_fn=_safe_collate,
    )

    model = model_class(
        num_classes=num_classes,
        dropout_rate=training_params["dropout_rate"],
        use_evidential=training_params.get("use_evidential", False),
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"  Parameters: {params:,} ({params / 1e6:.2f}M)")

    class_weights = None
    if mode == "static_weights":
        class_weights = compute_class_weights_from_dataset(train_dataset, num_classes, device)

    annealing_steps = None
    if mode == "evidential" and training_params.get("annealing_epochs"):
        annealing_steps = max(1, training_params["annealing_epochs"] * len(train_loader))

    criterion = get_criterion_for_mode(
        mode, num_classes, training_params,
        class_weights=class_weights,
        use_focal_loss=True,
        annealing_step=annealing_steps,
    )
    if verbose:
        print(f"  Criterion: {criterion.__class__.__name__}")
        if annealing_steps is not None:
            print(f"  Annealing steps: {annealing_steps}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_params["lr"],
        weight_decay=training_params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    trainer = get_trainer_for_mode(
        mode, model, train_loader, val_loader, device,
        early_stopping_patience, early_stopping_min_delta,
        verbose=False,
    )
    if verbose:
        print(f"  Trainer: {trainer.__class__.__name__}")

    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    training_start_time = time.time()

    pbar = tqdm(range(num_epochs), desc=f"{model_name}/{mode}", disable=not verbose)
    for epoch in pbar:
        train_loss, train_acc = trainer.train_epoch_optimized(
            optimizer, criterion, epoch + 1,
            use_amp=use_amp, gamma=gamma, w_min=w_min, w_max=w_max,
        )
        val_loss, val_acc, mean_unc, all_preds, all_labels, all_uncs = trainer.validate(
            criterion, n_samples=20,
        )
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            filename = f"best_{model_name}_{mode}_{datetime.now().strftime('%Y%m%d')}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'model_class': model_name,
                'training_mode': mode,
                'num_classes': num_classes,
                'use_evidential': training_params.get("use_evidential", False),
                'hyperparameters': training_params,
                'seed': training_params.get('seed', 42),
            }, os.path.join(run_save_dir, filename))

        pbar.set_postfix({
            'loss': f'{train_loss:.3f}',
            'acc': f'{train_acc:.3f}',
            'val_acc': f'{val_acc:.3f}',
            'best': f'{best_val_acc:.3f}',
        })

        if trainer.check_early_stopping(val_acc, epoch + 1):
            if verbose:
                tqdm.write(f"  Early stopping at epoch {epoch + 1} (best val acc: {best_val_acc:.4f})")
            break

    total_time = time.time() - training_start_time
    if verbose:
        print(f"\n{'=' * 80}")
        print(f"TRAINING COMPLETE  |  Best Val Acc: {best_val_acc:.4f}  |  "
              f"Epochs: {len(history['train_loss'])}  |  Time: {total_time / 60:.1f} min")
        print(f"{'=' * 80}\n")

    curve_filename = f"training_curves_{model_name}_{mode}.png"
    plot_training_curves(history, os.path.join(run_save_dir, curve_filename))

    history_filename = f"history_{model_name}_{mode}.npz"
    np.savez(os.path.join(run_save_dir, history_filename), **history)

    training_info = {
        'model_name': model_name,
        'mode': mode,
        'best_val_acc': best_val_acc,
        'total_epochs': len(history['train_loss']),
        'total_time_minutes': total_time / 60,
        'hyperparameters': training_params,
        'num_classes': num_classes,
    }

    return model, history, training_info


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

from src.config.experiment_loader import load_model_config, resolve_experiments, get_training_params
from src.utils.transforms import build_transforms
from src.data_loader.NoduleMNIST3DDataset import NoduleMNIST3DDataset
from src.data_loader.lidc_nodule_loader import CachedDataset


def load_splits(dataset_key, data_cfg, spatial_size):
    transforms = build_transforms(spatial_size)

    if dataset_key == "lidc":
        train_ds = CachedDataset(data_cfg.get("lidc_cache_train", "./cache/train"), transform=transforms)
        val_ds = CachedDataset(data_cfg.get("lidc_cache_val", "./cache/val"), transform=transforms)
        test_ds = CachedDataset(data_cfg.get("lidc_cache_test", "./cache/test"), transform=transforms)
        return train_ds, val_ds, test_ds, 2

    if dataset_key == "nodulemnist":
        train_ds = NoduleMNIST3DDataset(split="train", transform=transforms)
        val_ds = NoduleMNIST3DDataset(split="val", transform=transforms)
        test_ds = NoduleMNIST3DDataset(split="test", transform=transforms)
        return train_ds, val_ds, test_ds, 2

    raise ValueError(f"Unsupported dataset: {dataset_key} (expected 'lidc' or 'nodulemnist')")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _build_parser():
    p = argparse.ArgumentParser(description="YAML-driven training/evaluation runner")
    p.add_argument("--config_dir", default=None, help="Directory with per-model YAML configs")
    p.add_argument("--model", required=True, help="Model name (YAML file basename)")
    p.add_argument("--dataset", required=True, help="Dataset key from YAML")
    p.add_argument("--mode", required=True, help="Training mode key from YAML")
    p.add_argument("--save_dir", default=None, help="Override checkpoint save directory")
    p.add_argument("--seed", type=int, default=42, help="Global random seed for reproducibility")
    return p


def main():
    args = _build_parser().parse_args()
    _seed_everything(args.seed)

    if args.model not in MODEL_REGISTRY:
        raise ValueError(f"Model '{args.model}' not found in MODEL_REGISTRY")

    model_config = load_model_config(args.model, args.config_dir)
    experiments = resolve_experiments(model_config, dataset=args.dataset, mode=args.mode)
    model_class = MODEL_REGISTRY[args.model]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for experiment in experiments:
        train_cfg = experiment.get("train", {})
        loss_cfg = experiment.get("loss", {})
        data_cfg = experiment.get("data", {})
        mode = experiment["mode"]

        dataset_suffix = experiment["dataset"]

        save_dir = args.save_dir or f"./saves/train_models_{dataset_suffix}"
        os.makedirs(save_dir, exist_ok=True)

        spatial_size = data_cfg.get("spatial_size")
        if spatial_size and spatial_size > 0:
            spatial_size = (spatial_size, spatial_size, spatial_size)
        else:
            spatial_size = None

        train_dataset, val_dataset, _, num_classes = load_splits(
            experiment["dataset"], data_cfg, spatial_size
        )
        training_params = get_training_params(experiment)
        training_params['seed'] = args.seed

        train_model_with_mode(
            model_class=model_class,
            mode=mode,
            training_params=training_params,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            num_classes=num_classes,
            num_epochs=train_cfg.get("num_epochs", 300),
            batch_size=train_cfg.get("batch_size", 16),
            device=device,
            save_dir=save_dir,
            use_amp=True,
            num_workers=train_cfg.get("num_workers", 4),
            early_stopping_patience=train_cfg.get("patience", 25),
            early_stopping_min_delta=train_cfg.get("min_delta", 0.0005),
            w_min=loss_cfg.get("w_min", 0.7),
            w_max=loss_cfg.get("w_max", 1.5),
            gamma=loss_cfg.get("gamma", 2.0),
        )


if __name__ == "__main__":
    main()
