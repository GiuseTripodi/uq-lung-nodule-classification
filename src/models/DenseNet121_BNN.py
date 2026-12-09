import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch.nn as nn
import torch.nn.functional as F
import monai
from src.models.BaseBNNModel import BaseBNNModel


class DenseNet121_BNN(BaseBNNModel):
    """
    Bayesian DenseNet121 with custom dropout before final classifier
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        densenet = monai.networks.nets.DenseNet121(
            spatial_dims=3,
            in_channels=1,
            out_channels=self.num_classes  # Temporary, we'll replace the classifier
        )

        self.features = densenet.features

        feature_dim = 1024

        # Add global pooling
        self.norm = nn.BatchNorm3d(feature_dim)
        self.relu = nn.ReLU(inplace=True)
        self.global_pool = nn.AdaptiveAvgPool3d(1)

        self.dropout = nn.Dropout(self.dropout_rate)

        self.fc = nn.Linear(feature_dim, self.num_classes)

    def forward(self, x):
        """Forward pass with custom dropout"""
        # Extract features from DenseNet backbone
        features = self.features(x)  # [batch_size, 1024, H, W, D]

        # Final batch norm + ReLU (part of DenseNet design)
        features = self.norm(features)
        features = self.relu(features)
        features = self.global_pool(features)  # [batch_size, 1024, 1, 1, 1]
        features = features.view(features.size(0), -1)  # [batch_size, 1024]

        features = self.dropout(features)

        logits = self.fc(features)  # [batch_size, num_classes]

        if self.use_evidential:
            logits = F.relu(logits)

        return logits


    def print_name(self):
        return "DenseNet121_BNN"
