import torch
import torch.nn as nn
import torch.nn.functional as F
import monai
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.BaseBNNModel import BaseBNNModel


class ResNet18_BNN_3D(BaseBNNModel):
    """
    3D ResNet-18 with dual uncertainty estimation:
    1. MC Dropout (original)
    2. Evidential Deep Learning (new)

    ~33M parameters (smaller than DenseNet121)
    ~5x faster training

    FIXED: Simplified dropout - single layer before final classifier
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        # Base ResNet18 backbone
        self.backbone = monai.networks.nets.ResNet(
            block=monai.networks.nets.ResNetBlock,
            layers=[2, 2, 2, 2],
            block_inplanes=[64, 128, 256, 512],
            spatial_dims=3,
            n_input_channels=1,
            num_classes=self.num_classes,  # Output features (not final classes)
            conv1_t_size=7,
            conv1_t_stride=2
        )

        # Remove the original FC layer
        self.backbone.fc = nn.Identity()

        # Add single dropout layer before classification head
        self.dropout = nn.Dropout(self.dropout_rate)

        # Classification head
        in_features = 512
        self.fc = nn.Linear(in_features, self.num_classes)

    def forward(self, x):
        """Standard forward pass"""
        # Pass through backbone
        x = self.backbone(x)  # [batch_size, 512]

        # Dropout before final layer
        x = self.dropout(x)

        # Final classification
        x = self.fc(x)

        if self.use_evidential:
            # Evidential: ensure non-negative evidence
            x = F.relu(x)

        return x

    def _compute_predictive_variance(self, alpha, S):
        """
        Compute predictive variance (aleatoric uncertainty).

        For Dirichlet distribution:
        Var[p_k] = alpha_k (S - alpha_k) / (S^2 * (S + 1))
        """
        variance = alpha * (S - alpha) / (S ** 2 * (S + 1))  # [batch_size, num_classes]
        total_variance = variance.sum(dim=1)  # [batch_size]
        return total_variance.sqrt()  # Standard deviation

    def print_name(self):
        return "ResNet18_BNN_3D"


