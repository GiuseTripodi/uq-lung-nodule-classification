import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import time
import torch.nn.functional as F


# ============================================================================
# EARLY STOPPING
# ============================================================================
class EarlyStopping:
    """
    Early stopping to stop training when validation performance stops improving.

    Args:
        patience: How many epochs to wait after last improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' for loss, 'max' for accuracy
        verbose: Print messages
    """

    def __init__(self, patience=10, min_delta=0.0, mode='max', verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

        if mode == 'min':
            self.monitor_op = np.less
            self.min_delta *= -1
        else:  # mode == 'max'
            self.monitor_op = np.greater

    def __call__(self, current_score, epoch):
        """
        Call this at the end of each epoch with validation metric.

        Args:
            current_score: Current validation metric (loss or accuracy)
            epoch: Current epoch number

        Returns:
            True if should stop training, False otherwise
        """
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            if self.verbose:
                print(f"📌 Initial best score: {current_score:.4f}")
        elif self.monitor_op(current_score, self.best_score + self.min_delta):
            # Improvement
            if self.verbose:
                print(f"✅ Validation improved from {self.best_score:.4f} to {current_score:.4f}")
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(
                    f"⚠️  No improvement for {self.counter}/{self.patience} epochs (best: {self.best_score:.4f} at epoch {self.best_epoch})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"\n🛑 Early stopping triggered! Best score: {self.best_score:.4f} at epoch {self.best_epoch}")

        return self.early_stop


class MixedPrecisionTrainer:
    """
    Use FP16 for ~2x speedup with minimal accuracy loss
    """

    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.scaler = GradScaler()

    def train_step(self, inputs, labels, criterion):
        """Single training step with mixed precision"""
        self.optimizer.zero_grad()

        # Forward in FP16
        with autocast():
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)

        # Backward with scaling
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        return loss.item()


class SimpleTrainer:
    """
    Standard trainer without uncertainty weighting, with early stopping support.

    Features:
    - Mixed precision training
    - Gradient clipping
    - Early stopping to prevent overfitting
    """

    def __init__(self, model, train_loader, val_loader, device='cuda',
                 early_stopping_patience=15, early_stopping_min_delta=0.001, verbose=True):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.verbose = verbose

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=early_stopping_min_delta,
            mode='max',  # Maximize validation accuracy
            verbose=verbose
        )

        if self.verbose:
            print("Trainer initialized =====================")

    @staticmethod
    def _prepare_labels(labels):
        """Normalize labels to 1D int64 targets expected by CE/Focal losses."""
        if labels.dim() > 1:
            labels = labels.view(-1)
        return labels.long()

    def _validate_label_range(self, labels, num_classes, context='train'):
        """Raise a clear error before CUDA kernels fail with device-side asserts."""
        if labels.numel() == 0:
            raise ValueError(f"Empty labels tensor in {context} batch")

        label_min = int(labels.min().item())
        label_max = int(labels.max().item())
        if label_min < 0 or label_max >= int(num_classes):
            raise ValueError(
                f"Label range [{label_min}, {label_max}] does not fit model output classes={int(num_classes)} "
                f"in {context}."
            )


    def train_epoch_optimized(self, optimizer, criterion, epoch, use_amp=True, gamma=None, w_min=None, w_max=None):
        """
        Standard training epoch with optional mixed precision.

        Args:
            optimizer: PyTorch optimizer
            criterion: Loss function
            epoch: Current epoch number
            use_amp: Whether to use mixed precision training

        Returns:
            train_loss: Average training loss
            train_acc: Training accuracy
        """
        self.model.train()

        # Training loop
        total_loss = 0
        correct = 0
        total = 0

        scaler = GradScaler() if use_amp else None

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False, disable=not self.verbose)
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            labels = self._prepare_labels(labels)

            optimizer.zero_grad()

            # Forward pass (with optional mixed precision)
            if use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    self._validate_label_range(labels, num_classes=outputs.shape[1], context='train')
                    loss = criterion(outputs, labels)

                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = self.model(inputs)
                self._validate_label_range(labels, num_classes=outputs.shape[1], context='train')
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

            # Metrics
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / total
            })

        return total_loss / len(self.train_loader), correct / total

    def validate(self, criterion, n_samples=None):
        """
        Validation without uncertainty (for compatibility).

        Args:
            criterion: Loss function
            n_samples: Ignored (for compatibility with EfficientUncertaintyTrainer)

        Returns:
            val_loss: Average validation loss
            val_acc: Validation accuracy
            mean_unc: Always 0.0 (no uncertainty)
            all_predictions: Prediction probabilities
            all_labels: True labels
            all_uncertainties: Always zeros (no uncertainty)
        """
        self.model.eval()

        total_loss = 0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch_data in tqdm(self.val_loader, desc="Validation", leave=False, disable=not self.verbose):
                inputs = batch_data[0].to(self.device)
                labels = batch_data[1].to(self.device)
                labels = self._prepare_labels(labels)

                # Standard forward pass
                outputs = self.model(inputs)
                probs = F.softmax(outputs, dim=-1)
                self._validate_label_range(labels, num_classes=outputs.shape[1], context='validation')

                loss = criterion(outputs, labels)

                # Handle both scalar and per-sample losses
                if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                    loss = loss.mean()

                total_loss += loss.item()

                all_predictions.append(probs.cpu())
                all_labels.append(labels.cpu())

        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        # No uncertainty - just zeros
        all_uncertainties = torch.zeros(len(all_labels))

        preds = all_predictions.argmax(dim=1)
        accuracy = (preds == all_labels).float().mean().item()
        mean_unc = 0.0  # No uncertainty

        # Compute AUC if binary
        if all_predictions.shape[1] == 2:
            try:
                auc = roc_auc_score(all_labels.numpy(), all_predictions[:, 1].numpy())
                if self.verbose:
                    print(f"  Val Loss: {total_loss / len(self.val_loader):.4f}, "
                          f"Val Acc: {accuracy:.4f}, AUC: {auc:.4f}")
            except:
                if self.verbose:
                    print(f"  Val Loss: {total_loss / len(self.val_loader):.4f}, "
                          f"Val Acc: {accuracy:.4f}")
        else:
            if self.verbose:
                print(f"  Val Loss: {total_loss / len(self.val_loader):.4f}, "
                      f"Val Acc: {accuracy:.4f}")

        return (total_loss / len(self.val_loader), accuracy, mean_unc,
                all_predictions, all_labels, all_uncertainties)

    def check_early_stopping(self, val_acc, epoch):
        """
        Check if training should stop early.

        Args:
            val_acc: Current validation accuracy
            epoch: Current epoch number

        Returns:
            True if should stop, False otherwise
        """
        return self.early_stopping(val_acc, epoch)


# ============================================================================
# SMART UNCERTAINTY COMPUTATION
# ============================================================================

class SmartUncertaintyScheduler:
    """
    Don't compute uncertainty every epoch!

    Strategy:
    - Early epochs (0-10): Skip uncertainty (focus on learning)
    - Mid epochs (10-30): Compute every 5 epochs
    - Late epochs (30+): Compute every 2 epochs
    """

    def __init__(self, total_epochs=50):
        self.total_epochs = total_epochs

    def should_compute_uncertainty(self, epoch):
        """Decide if we should compute uncertainty this epoch"""
        if epoch < 10:
            return False  # Skip early training
        elif epoch < 30:
            return epoch % 5 == 0  # Every 5 epochs
        else:
            return epoch % 2 == 0  # Every 2 epochs

    def get_n_samples(self, epoch):
        """Adaptive MC samples: fewer early, more later"""
        if epoch < 20:
            return 20  # Quick uncertainty
        elif epoch < 40:
            return 30  # Standard uncertainty
        else:
            return 50  # High-quality uncertainty


def compute_class_weights_from_dataset(dataset, num_classes, device):
    import torch
    labels = []
    for i in range(len(dataset)):
        _, y = dataset[i]
        if torch.is_tensor(y):
            y = int(y.item())
        labels.append(y)
    labels = torch.tensor(labels)
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    weights = 1.0 / (class_counts + 1e-6)
    weights = weights * (num_classes / weights.sum())  # normalize
    return weights.to(device)
