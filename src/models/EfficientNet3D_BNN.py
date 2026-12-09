import os
import sys
import torch.nn as nn
import torch.nn.functional as F
import monai

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.BaseBNNModel import BaseBNNModel


class EfficientNet3D_BNN(BaseBNNModel):
    """
    EfficientNet 3D backbone with MC Dropout + Evidential support.
    Uses MONAI EfficientNetBN and adds a lightweight dropout head.
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False,
                 in_channels=1, model_name="efficientnet-b0"):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        self.backbone = monai.networks.nets.EfficientNetBN(
            model_name=model_name,
            spatial_dims=3,
            in_channels=in_channels,
            num_classes=self.num_classes
        )

        feature_dim = self.backbone._fc.in_features
        self.backbone._fc = nn.Identity()
        self.backbone._dropout = nn.Identity()

        self.dropout = nn.Dropout(self.dropout_rate)
        self.fc = nn.Linear(feature_dim, self.num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = self.dropout(features)
        logits = self.fc(features)

        if self.use_evidential:
            logits = F.relu(logits)

        return logits

    def print_name(self):
        return "EfficientNet3D_BNN"

