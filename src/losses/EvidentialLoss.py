import torch
import torch.nn as nn
import torch.nn.functional as F
import monai


class EvidentialLoss(nn.Module):
    """
    Loss function for Evidential Deep Learning.

    Based on: "Evidential Deep Learning to Quantify Classification Uncertainty"
    (Sensoy et al., NeurIPS 2018)
    """

    def __init__(self, num_classes=2, lambda_reg=0.01, annealing_step=None):
        """
        Args:
            num_classes: Number of classes
            lambda_reg: Regularization weight (0.01-0.1)
            annealing_step: If not None, gradually increase lambda_reg during training
        """
        super().__init__()
        self.num_classes = num_classes
        self.lambda_reg = lambda_reg
        self.annealing_step = annealing_step
        self.current_step = 0

    def forward(self, evidence, labels):
        """
        Args:
            evidence: [batch_size, num_classes] - Model output (non-negative)
            labels: [batch_size] - True labels (integers)

        Returns:
            loss: Scalar loss value
        """
        # Dirichlet parameters
        alpha = evidence + 1.0  # [batch_size, num_classes]
        S = alpha.sum(dim=1, keepdim=True)  # [batch_size, 1]

        # One-hot encode labels
        labels_one_hot = F.one_hot(labels, num_classes=self.num_classes).float()

        # === 1. Bayesian Risk (Expected Squared Loss) ===
        pred = alpha / S
        err = (labels_one_hot - pred) ** 2
        var = pred * (1.0 - pred) / (S + 1.0)
        loss_cls = (err + var).sum(dim=1).mean()

        # === 2. KL Divergence Regularization ===
        alpha_tilde = labels_one_hot + (1.0 - labels_one_hot) * alpha
        S_tilde = alpha_tilde.sum(dim=1, keepdim=True)

        kl = (
                torch.lgamma(S)
                - torch.lgamma(S_tilde)
                - torch.lgamma(alpha).sum(dim=1, keepdim=True)
                + torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
        )
        kl += ((alpha - alpha_tilde) * (torch.digamma(alpha) - torch.digamma(S))).sum(dim=1, keepdim=True)

        loss_reg = kl.mean()

        # === Annealing (optional) ===
        if self.annealing_step is not None:
            lambda_t = min(1.0, self.current_step / self.annealing_step) * self.lambda_reg
            self.current_step += 1
        else:
            lambda_t = self.lambda_reg

        # Total loss
        total_loss = loss_cls + lambda_t * loss_reg

        return total_loss
