import torch
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from sklearn.metrics import roc_auc_score
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import time
from src.trainer.Trainer import SimpleTrainer, SmartUncertaintyScheduler


# ============================================================================
# EFFICIENT UNCERTAINTY TRAINER (FIXED WITH ZHOU ET AL. APPROACH)
# ============================================================================

class EfficientUncertaintyTrainer(SimpleTrainer):
    """
    FIXED: Uncertainty-driven training using Zhou et al. (ACL 2020) approach.
    """

    def __init__(self, model, train_loader, val_loader, device='cuda',
                 num_uncertainty_samples=50, mc_samples=50,
                 early_stopping_patience=15, early_stopping_min_delta=0.001, warmup_epochs=10, verbose=True):
        """
        Args:
            model: Your BNN model
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            device: cuda or cpu
            num_uncertainty_samples: Size of random subset (Zhou et al. used 1000, we use 100)
            mc_samples: Number of MC Dropout forward passes
            early_stopping_patience: Patience for early stopping
            early_stopping_min_delta: Min improvement for early stopping
        """
        super().__init__(model, train_loader, val_loader, device, early_stopping_patience, early_stopping_min_delta, verbose=verbose)
        self.num_uncertainty_samples = num_uncertainty_samples
        self.mc_samples = mc_samples
        self.warmup_epochs = warmup_epochs
        # Schedulers
        self.unc_scheduler = SmartUncertaintyScheduler()
        # Track class count from the model and keep per-class weights on device.
        self.num_classes = int(getattr(model, 'num_classes', 2))
        if self.num_classes <= 0:
            raise ValueError(f"Invalid num_classes={self.num_classes} in model {model.__class__.__name__}")
        self.class_weights = torch.ones(self.num_classes, device=device)

    def _validate_label_range(self, labels, num_classes=None, context='train'):
        """Validate labels to avoid CUDA device-side asserts from invalid indices."""
        if labels.numel() == 0:
            raise ValueError(f"Empty labels tensor in {context} batch")

        label_min = int(labels.min().item())
        label_max = int(labels.max().item())
        if label_min < 0 or label_max >= self.num_classes:
            raise ValueError(
                f"Label range [{label_min}, {label_max}] is invalid for num_classes={self.num_classes} "
                f"in {context}."
            )

    def update_class_weights_from_validation(self, n_mc_samples, gamma=2.0, w_min=0.5, w_max=2.0):
        """

        Returns:
            class_weights: [num_classes] tensor for weighted loss
        """
        class_correct = {label: 0 for label in range(self.num_classes)}
        class_total = {label: 0 for label in range(self.num_classes)}
        class_uncertainty = {label: [] for label in range(self.num_classes)}

        if self.verbose:
            print(f"\n🔍 Computing validation-based class weights...")
        start_time = time.time()

        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc="Val Uncertainty", leave=False, disable=not self.verbose):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                if labels.dim() > 1:
                    labels = labels.view(-1)
                labels = labels.long()
                self._validate_label_range(labels, context='validation')

                # Get uncertainty with MCD
                mean_pred, epistemic, aleatoric, total = self.model.predict_with_mcd_uncertainty(
                    inputs, n_samples=n_mc_samples
                )
                preds = mean_pred.argmax(dim=1)

                # Track per-class metrics
                for label in range(self.num_classes):
                    mask = (labels == label)
                    class_correct[label] += (preds[mask] == labels[mask]).sum().item()
                    class_total[label] += mask.sum().item()

                    if mask.sum() > 0:
                        class_uncertainty[label].extend(total[mask].cpu().numpy())

        elapsed = time.time() - start_time

        # Compute metrics
        class_acc = {
            label: class_correct[label] / (class_total[label] + 1e-8)
            for label in range(self.num_classes)
        }
        avg_uncertainty = {
            label: np.mean(unc_list) if unc_list else 0.5
            for label, unc_list in class_uncertainty.items()
        }

        # Compute weights: inverse accuracy × aleatoric uncertainty
        weights = []
        for label in range(self.num_classes):
            acc_weight = 1.0 / (class_acc[label] + 0.1)
            unc_weight = avg_uncertainty[label] + 0.5
            weights.append(acc_weight * unc_weight)

        # Normalize to [w_min, w_max]
        max_weight = max(weights) if weights else 1.0
        if max_weight <= 0:
            max_weight = 1.0
        weights = [np.clip(w / max_weight * gamma, w_min, w_max) for w in weights]

        self.class_weights = torch.tensor(weights, device=self.device)

        # Print diagnostics
        if self.verbose:
            print(f"✅ Computed in {elapsed:.1f}s")
            print(f"📊 Validation Metrics:")
            preview_classes = min(self.num_classes, 8)
            for label in range(preview_classes):
                print(
                    f"   Class {label}: Acc={class_acc[label]:.3f}, "
                    f"Unc={avg_uncertainty[label]:.3f}, Weight={weights[label]:.3f}"
                )
            if self.num_classes > preview_classes:
                print(f"   ... {self.num_classes - preview_classes} more classes")


    def train_epoch_optimized(self, optimizer, criterion, epoch, use_amp=True, gamma=2.0, w_min=0.5, w_max=2.0):
        assert getattr(criterion, 'reduction', 'none') == 'none', (
            f"EfficientUncertaintyTrainer requires criterion with reduction='none' "
            f"for per-sample uncertainty weighting, got reduction='{getattr(criterion, 'reduction', 'unknown')}'"
        )
        self.model.train()

        # Check if we should compute uncertainty this epoch
        # WARMUP: Don't use uncertainty weighting for first 10 epochs
        if epoch >= self.warmup_epochs and self.unc_scheduler.should_compute_uncertainty(epoch):
            n_samples = self.unc_scheduler.get_n_samples(epoch)
            self.update_class_weights_from_validation(n_mc_samples=n_samples, gamma=gamma, w_min=w_min, w_max=w_max)

        # Training loop
        total_loss = 0
        correct = 0
        total = 0

        scaler = GradScaler() if use_amp else None

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", leave=False, disable=not self.verbose)
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            if labels.dim() > 1:
                labels = labels.view(-1)
            labels = labels.long()
            self._validate_label_range(labels, context='train')
            # Get class weights for this batch
            batch_weights = self.class_weights[labels]

            optimizer.zero_grad()

            # Forward pass (with optional mixed precision)
            if use_amp:
                with autocast():
                    outputs = self.model(inputs)
                    loss = criterion(outputs, labels)
                    # Apply class weights
                    loss = (loss * batch_weights).mean()

                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                loss = (loss * batch_weights).mean()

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

