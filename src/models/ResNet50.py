import torch
import torch.nn as nn
import torch.nn.functional as F
import monai


class ResNet50_3D(nn.Module):
    def __init__(self, num_classes=2, in_channels=1, dropout_rate=0.5, use_evidential=True):
        super().__init__()

        # MONAI 3D ResNet-18
        self.backbone = monai.networks.nets.ResNet(
            block=monai.networks.nets.ResNetBlock,
            layers=[3, 4, 6, 3],          # ResNet-50
            block_inplanes=[64, 128, 256, 512],
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=num_classes,
            conv1_t_size=7,
            conv1_t_stride=2,
        )

    def forward(self, x):
        return self.backbone(x)

    def print_name(self):
        return "ResNet50_3D"
