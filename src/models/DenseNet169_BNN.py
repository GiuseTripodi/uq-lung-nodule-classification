import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import torch.nn as nn
import torch.nn.functional as F
import monai
from src.models.BaseBNNModel import BaseBNNModel

class DenseNet169_BNN(BaseBNNModel):
    """
    Bayesian DenseNet169 with:
    - MC Dropout uncertainty quantification
    - Evidential Deep Learning support
    - Custom dropout layer before final classifier

    FIXED: Proper feature extraction with global pooling
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        densenet = monai.networks.nets.DenseNet169(
            spatial_dims=3,
            in_channels=1,
            out_channels=num_classes
        )

        self.features = densenet.features

        feature_dim = 1664

        self.norm = nn.BatchNorm3d(feature_dim)
        self.relu = nn.ReLU(inplace=True)
        self.global_pool = nn.AdaptiveAvgPool3d(1)  # Required for spatial→vector

        self.dropout = nn.Dropout(self.dropout_rate)

        self.classifier = nn.Linear(feature_dim, self.num_classes)

    def forward(self, x):
        """Standard forward pass with custom dropout"""
        # Extract features from DenseNet backbone
        features = self.features(x)  # [batch_size, 1664, H, W, D]

        # Post-processing (following DenseNet design)
        features = self.norm(features)
        features = self.relu(features)
        features = self.global_pool(features)  # [batch_size, 1664, 1, 1, 1]
        features = features.view(features.size(0), -1)  # [batch_size, 1664]

        features = self.dropout(features)

        # Final classification
        logits = self.classifier(features)  # [batch_size, num_classes]

        if self.use_evidential:
            logits = F.relu(logits)

        return logits


    def print_name(self):
        return "DenseNet169_BNN"
