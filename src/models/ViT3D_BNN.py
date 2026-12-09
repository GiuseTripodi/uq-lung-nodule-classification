import os
import sys
import torch.nn as nn
import torch.nn.functional as F
import monai

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.BaseBNNModel import BaseBNNModel


class ViT3D_BNN(BaseBNNModel):
    """
    3D ViT classifier (MONAI) with MC Dropout + Evidential support.
    Resizes inputs to the configured img_size to keep patching consistent.
    """

    def __init__(self, num_classes=2, dropout_rate=0.5, use_evidential=False,
                 in_channels=1, img_size=(48, 48, 48), patch_size=(16, 16, 16),
                 hidden_size=288, mlp_dim=576, num_layers=6, num_heads=8,
                 pos_embed_type="sincos"):
        super().__init__(num_classes=num_classes,
                         dropout_rate=dropout_rate,
                         use_evidential=use_evidential)

        self.img_size = tuple(img_size)
        self.vit = monai.networks.nets.ViT(
            in_channels=in_channels,
            img_size=self.img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            proj_type="conv",
            pos_embed_type=pos_embed_type,
            classification=False,
            dropout_rate=self.dropout_rate,
            spatial_dims=3
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        if x.shape[2:] != self.img_size:
            x = F.interpolate(x, size=self.img_size, mode="trilinear", align_corners=False)

        tokens, _ = self.vit(x)   # [B, n_patches+1, hidden_size]
        cls_token = tokens[:, 0]  # CLS token [B, hidden_size]
        logits = self.classifier(self.dropout(cls_token))

        if self.use_evidential:
            logits = F.relu(logits)

        return logits

    def print_name(self):
        return "ViT3D_BNN"
