import os
import sys
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.BaseBNNModel import BaseBNNModel


class SwinViT3D_BNN(BaseBNNModel):
    """
    3D Swin Transformer classifier using MONAI's SwinUNETR encoder backbone.

    The swinViT encoder produces 5 hierarchical feature maps; we take the
    deepest bottleneck (hidden[-1], shape [B, feature_size*16, D', H', W']),
    apply global average pooling, and classify with a linear head.
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False,
                 in_channels=1, feature_size=24, window_size=4):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        self.swin = SwinUNETR(
            in_channels=in_channels,
            out_channels=num_classes,
            feature_size=feature_size,
            drop_rate=dropout_rate,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            window_size=window_size,
            spatial_dims=3,
        )

        # Deepest hidden state has feature_size * 16 channels (5 stages: *1,*2,*4,*8,*16)
        bottleneck_dim = feature_size * 16
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(bottleneck_dim, num_classes)

    def forward(self, x):
        hidden_states = self.swin.swinViT(x, self.swin.normalize)
        # hidden_states[-1]: [B, bottleneck_dim, D', H', W']
        features = hidden_states[-1].mean(dim=[2, 3, 4])  # [B, bottleneck_dim]
        features = self.dropout(features)
        logits = self.classifier(features)

        if self.use_evidential:
            logits = F.relu(logits)

        return logits

    def print_name(self):
        return "SwinViT3D_BNN"
