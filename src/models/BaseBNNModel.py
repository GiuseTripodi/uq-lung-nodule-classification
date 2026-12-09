import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import monai
from abc import ABC, abstractmethod


class BaseBNNModel(ABC, nn.Module):
    """
    General BNN Network, that the child will have to implement
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False):
        """
        Abstract base class for BNN classifiers with:
        - MC Dropout predictive uncertainty
        - Evidential predictive uncertainty
        """
        super().__init__()
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.use_evidential = use_evidential

    @abstractmethod
    def forward(self, x):
        """
        Child classes must implement forward(x) and output logits or evidence
        of shape [batch_size, num_classes].
        """
        pass

    # ---------- Shared MC Dropout uncertainty ----------
    def predict_with_mcd_uncertainty(self, x, n_samples=50):
        """MC Dropout uncertainty estimation"""
        self.train()

        # Keep BN in eval mode for stable statistics
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

        predictions = []
        with torch.no_grad():
            for _ in range(n_samples):
                logits = self.forward(x)
                probs = F.softmax(logits, dim=-1)
                predictions.append(probs)

        predictions = torch.stack(predictions)
        mean_pred = predictions.mean(dim=0)

        # Variance across multiple MC samples - Kendall & Gal (2017):
        epistemic_unc = predictions.var(dim=0).sum(dim=-1).sqrt()

        # MC Dropout does not measure aleatoric uncertainty
        total_unc = epistemic_unc

        # MC Dropout does not measure aleatoric uncertainty
        return mean_pred, epistemic_unc, epistemic_unc, total_unc

    # ---------- Shared Evidential uncertainty ----------
    def predict_with_uncertainty_evidential(self, x):
        """Evidential uncertainty estimation from Sensoy et al. (2018):"""
        if not self.use_evidential:
            raise ValueError("Model not configured for evidential learning. Set use_evidential=True")

        self.eval()

        with torch.no_grad():
            evidence = self.forward(x)
            alpha = evidence + 1.0
            S = alpha.sum(dim=1, keepdim=True)

            mean_pred = alpha / S

            epistemic_unc = self.num_classes / S.squeeze()

            variance = alpha * (S - alpha) / (S ** 2 * (S + 1))

            aleatoric_unc = variance.sum(dim=1).sqrt()

            # EDL compute both epistemic and aleatoric uncertainty
            total_unc = epistemic_unc + aleatoric_unc

        return mean_pred, epistemic_unc, aleatoric_unc, total_unc

    @abstractmethod
    def print_name(self):
        pass
