import os
import sys
import torch.nn as nn
import torch.nn.functional as F
import monai

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.BaseBNNModel import BaseBNNModel


class DenseNet121_3D(BaseBNNModel):
    """
    Classic 3D DenseNet121 backbone with a simple dropout head.
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False, in_channels=1):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        self.backbone = monai.networks.nets.DenseNet121(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=self.num_classes
        )

        self.dropout = nn.Dropout(self.dropout_rate)

    def forward(self, x):
        logits = self.backbone(x)
        logits = self.dropout(logits)

        if self.use_evidential:
            logits = F.relu(logits)

        return logits

    def print_name(self):
        return "DenseNet121_3D"

