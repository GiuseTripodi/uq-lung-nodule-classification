import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.FocalLoss import FocalLoss


class DifferentiableECESurrogate(nn.Module):
    """
    Soft-binned differentiable ECE surrogate.

    Uses Gaussian soft assignment of confidences to bins, then computes:
        sum_k (bin_mass_k / N) * |bin_conf_k - bin_acc_k|
    """

    def __init__(self, n_bins: int = 15, sigma: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.n_bins = n_bins
        self.sigma = sigma
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        conf, preds = probs.max(dim=1)
        correct = (preds == targets).float()

        centers = torch.linspace(0.0, 1.0, self.n_bins, device=logits.device).view(1, -1)
        conf_col = conf.unsqueeze(1)

        weights = torch.exp(-0.5 * ((conf_col - centers) / self.sigma) ** 2)
        weights = weights / (weights.sum(dim=1, keepdim=True) + self.eps)

        bin_mass = weights.sum(dim=0) + self.eps
        bin_conf = (weights * conf_col).sum(dim=0) / bin_mass
        bin_acc = (weights * correct.unsqueeze(1)).sum(dim=0) / bin_mass

        n = logits.size(0)
        ece = ((bin_mass / (n + self.eps)) * (bin_conf - bin_acc).abs()).sum()
        return ece


class CalibrationAwareFocalLoss(nn.Module):
    """
    Focal loss + differentiable ECE surrogate:
        L = L_focal + lambda_cal * L_ece
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        lambda_cal: float = 0.05,
        n_bins: int = 15,
        sigma: float = 0.05
    ):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, reduction='mean')
        self.ece = DifferentiableECESurrogate(n_bins=n_bins, sigma=sigma)
        self.lambda_cal = lambda_cal

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal_loss = self.focal(logits, targets)
        ece_loss = self.ece(logits, targets)
        return focal_loss + self.lambda_cal * ece_loss

