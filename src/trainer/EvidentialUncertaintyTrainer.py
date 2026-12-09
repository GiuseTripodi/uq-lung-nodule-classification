"""
Evidential Deep Learning Trainer

Fast, stable uncertainty-driven training using Evidential Deep Learning.

Key advantages over MC Dropout:
- 10-20× faster uncertainty computation (single forward pass)
- Separates epistemic and aleatoric uncertainty
- Validation-based weighting (no circular dependency)
- Class-level weights (more stable than sample-level)
- Early stopping to prevent overfitting
"""
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import time
from sklearn.metrics import roc_auc_score
from src.trainer.Trainer import SimpleTrainer, SmartUncertaintyScheduler


# Import EarlyStopping from the other trainer file
# Assuming it's in trainer.EfficientUncertaintyTrainer
# If in same file, no import needed - just use the class defined above




class EvidentialTrainer(SimpleTrainer):
    """
    Trainer for Evidential Deep Learning with uncertainty-driven class weighting and early stopping.
    """

    def __init__(self, model, train_loader, val_loader, device='cuda',
                 early_stopping_patience=15, early_stopping_min_delta=0.001, warmup_epochs=10, verbose=True):

        super().__init__(model, train_loader, val_loader, device, early_stopping_patience, early_stopping_min_delta, verbose=verbose)

        self.warmup_epochs = warmup_epochs
        self.unc_scheduler = SmartUncertaintyScheduler()

        # Track class count from the model and keep per-class weights on device.
        self.num_classes = int(getattr(model, 'num_classes', 2))
        if self.num_classes <= 0:
            raise ValueError(f"Invalid num_classes={self.num_classes} in model {model.__class__.__name__}")
        self.class_weights = torch.ones(self.num_classes, device=device)

        if self.verbose:
            print("🔬 Evidential Trainer initialized")
            print("   - Fast uncertainty (single pass)")
            print("   - Validation-based class weighting")
            print(f"   - Early stopping (patience={early_stopping_patience})")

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

    def update_class_weights_from_validation(self, gamma=2.0, w_min=0.5, w_max=2.0):
        """
        Compute class weights based on validation performance and aleatoric uncertainty.

        Strategy: Upweight classes that have:
        1. Lower accuracy (model struggles)
        2. Higher aleatoric uncertainty (inherently ambiguous)
        """
        self.model.eval()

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

                # Get uncertainty (single forward pass!)
                mean_pred, epistemic, aleatoric, total = self.model.predict_with_uncertainty_evidential(inputs)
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
        """
        Train one epoch with evidential loss and class weighting.

        Args:
            optimizer: Optimizer
            criterion: EvidentialLoss instance
            epoch: Current epoch number
            use_amp: Use automatic mixed precision
        """
        # Update class weights every 10 epochs
        if epoch >= self.warmup_epochs and self.unc_scheduler.should_compute_uncertainty(epoch):
            self.update_class_weights_from_validation(gamma=2.0, w_min=0.5, w_max=2.0)

        self.model.train()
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

            if use_amp:
                with autocast():
                    evidence = self.model(inputs)
                    loss = criterion(evidence, labels)

                    # Apply class weights
                    loss = (loss * batch_weights).mean()

                scaler.scale(loss).backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                evidence = self.model(inputs)
                loss = criterion(evidence, labels)
                loss = (loss * batch_weights).mean()

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

            # Metrics
            total_loss += loss.item()
            alpha = torch.relu(evidence) + 1
            preds = alpha.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / total
            })

        return total_loss / len(self.train_loader), correct / total

    def validate(self, criterion, n_samples=None):
        """Override to use Dirichlet mean (alpha/S) instead of softmax(evidence).

        softmax(evidence) is semantically wrong: evidence is already non-negative
        and represents Dirichlet concentration parameters, not logits.
        The correct class probability is the Dirichlet mean: alpha_k / S.
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for inputs, labels in tqdm(self.val_loader, desc="Validation", leave=False, disable=not self.verbose):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                if labels.dim() > 1:
                    labels = labels.view(-1)
                labels = labels.long()

                evidence = self.model(inputs)
                loss = criterion(evidence, labels)
                if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                    loss = loss.mean()
                total_loss += loss.item()

                alpha = torch.relu(evidence) + 1
                S = alpha.sum(dim=1, keepdim=True)
                probs = alpha / S

                all_predictions.append(probs.cpu())
                all_labels.append(labels.cpu())

        all_predictions = torch.cat(all_predictions)
        all_labels = torch.cat(all_labels)
        all_uncertainties = torch.zeros(len(all_labels))

        preds = all_predictions.argmax(dim=1)
        accuracy = (preds == all_labels).float().mean().item()
        avg_loss = total_loss / max(len(self.val_loader), 1)

        if self.verbose:
            auc_str = ""
            if all_predictions.shape[1] == 2:
                try:
                    auc = roc_auc_score(all_labels.numpy(), all_predictions[:, 1].numpy())
                    auc_str = f", AUC: {auc:.4f}"
                except Exception:
                    pass
            print(f"  Val Loss: {avg_loss:.4f}, Val Acc: {accuracy:.4f}{auc_str}")

        return avg_loss, accuracy, 0.0, all_predictions, all_labels, all_uncertainties

