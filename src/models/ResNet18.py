import torch
import torch.nn as nn
import torch.nn.functional as F
import monai

class ResNet18_3D(nn.Module):
    def __init__(self, num_classes=2, in_channels=1, dropout_rate=0.5, use_evidential=True):
        super().__init__()

        # MONAI 3D ResNet-18
        self.backbone = monai.networks.nets.ResNet(
            block=monai.networks.nets.ResNetBlock,
            layers=[2, 2, 2, 2],          # ResNet-18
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
        return "ResNet18_3D"

    # Dummy function just to simulate the uncertainty estimation, does not work since there are not dropout here

if __name__ == '__main__':
    import torch
    import numpy as np

    model = ResNet18_BNN_3D(num_classes=2)
    model.eval()

    # Dummy input
    x = torch.randn(1, 1, 32, 32, 32)

    # Check if predictions vary
    uncertainties = []
    for _ in range(100):
        _, _, _, unc = model.predict_with_uncertainty(x, n_samples=20)
        uncertainties.append(unc.item())

    print(f"Uncertainty values: {uncertainties[:10]}")
    print(f"Std of uncertainty: {np.std(uncertainties)}")

    # If std ≈ 0, then predictions are IDENTICAL (no dropout!)
    # If std > 0.001, then there's real stochasticity


