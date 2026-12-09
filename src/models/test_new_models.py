import torch

from src.models.EfficientNet3D_BNN import EfficientNet3D_BNN
from src.models.DenseNet121_3D import DenseNet121_3D
from src.models.ViT3D_BNN import ViT3D_BNN


def _smoke_test(model, input_shape=(1, 1, 48, 48, 48)):
    model.eval()
    x = torch.randn(*input_shape)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape[0] == input_shape[0]

    # MC Dropout check (small sample count for speed)
    mean_pred, _, _, _ = model.predict_with_mcd_uncertainty(x, n_samples=3)
    assert mean_pred.shape[0] == input_shape[0]

    # Evidential path check
    model.use_evidential = True
    model.eval()
    with torch.no_grad():
        evid_logits = model(x)
    assert torch.all(evid_logits >= 0)


if __name__ == "__main__":
    models = [
        EfficientNet3D_BNN(num_classes=2, dropout_rate=0.3, use_evidential=False),
        DenseNet121_3D(num_classes=2, dropout_rate=0.3, use_evidential=False),
        ViT3D_BNN(num_classes=2, dropout_rate=0.3, use_evidential=False),
    ]

    for model in models:
        _smoke_test(model)
        print(f"✅ Passed: {model.__class__.__name__}")

