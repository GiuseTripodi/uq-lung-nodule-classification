"""
Focal Loss for Imbalanced Classification
=========================================

Implementation of Focal Loss from:
"Focal Loss for Dense Object Detection" (Lin et al., 2017)

Used by Zahari et al. (2023) for lung nodule classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for binary/multi-class classification.

    Focal Loss = -α(1-p_t)^γ * log(p_t)

    where:
        p_t: predicted probability for the true class
        α: class balance weight (default: 0.25)
        γ: focusing parameter (default: 2.0)

    Args:
        alpha: Weighting factor in range (0,1) to balance positive/negative examples.
               Default: 0.25 (as used by Zahari et al.)
        gamma: Exponent of the modulating factor (1 - p_t)^γ.
               Default: 2.0 (as used by Zahari et al.)
        reduction: 'mean', 'sum', or 'none'. Default: 'mean'

    Reference:
        Zahari et al. (2023): "Quantifying the Uncertainty in 3D CT Lung Cancer
        Images Classification" - Used α=0.25, γ=2.0
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits from model (before softmax)
            targets: (N,) ground truth class indices

        Returns:
            loss: scalar if reduction='mean'/'sum', (N,) if reduction='none'
        """
        # Get class probabilities
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)  # p_t = probability of true class

        # Compute focal loss
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss

        # Apply reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:  # 'none'
            return focal_loss


class WeightedFocalLoss(nn.Module):
    """
    Focal Loss with per-class weights.

    Combines Focal Loss with class weighting for extreme imbalance.
    """

    def __init__(self, alpha=0.25, gamma=2.0, class_weights=None, reduction='mean'):
        super(WeightedFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.class_weights = class_weights
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices
        """
        # Standard cross-entropy with class weights
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.class_weights,
            reduction='none'
        )

        p_t = torch.exp(-ce_loss)

        # Focal weighting
        focal_weight = (1 - p_t) ** self.gamma
        focal_loss = self.alpha * focal_weight * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
