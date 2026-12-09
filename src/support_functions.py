import os
import sys
from pathlib import Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.ResNet18 import ResNet18_3D
from src.models.ResNet50 import ResNet50_3D
from src.models.DenseNet121_BNN import DenseNet121_BNN
from src.models.DenseNet169_BNN import DenseNet169_BNN
from src.models.ResNet18_BNN_3D import ResNet18_BNN_3D
from src.models.ResNet50_BNN_3D import ResNet50_BNN_3D
from src.models.EfficientNet3D_BNN import EfficientNet3D_BNN
from src.models.DenseNet121_3D import DenseNet121_3D
from src.models.ViT3D_BNN import ViT3D_BNN
from src.models.SwinViT3D_BNN import SwinViT3D_BNN

MODEL_CLASSES = {
    'DenseNet121_BNN': DenseNet121_BNN,
    'DenseNet169_BNN': DenseNet169_BNN,
    'ResNet18_BNN_3D': ResNet18_BNN_3D,
    'ResNet50_BNN_3D': ResNet50_BNN_3D,
    'ResNet18_3D': ResNet18_3D,
    'ResNet50_3D': ResNet50_3D,
    'EfficientNet3D_BNN': EfficientNet3D_BNN,
    'DenseNet121_3D': DenseNet121_3D,
    'ViT3D_BNN': ViT3D_BNN,
    'SwinViT3D_BNN': SwinViT3D_BNN,
}
def find_adaptive_trained_models(models_dir):
    """
    Find models trained with the adaptive training system.

    New directory structure:
        saves/models/lidc_adaptive/
        ├── DenseNet121_BNN_baseline/
        │   └── best_DenseNet121_BNN_baseline_20250122.pth
        ├── DenseNet121_BNN_mc_dropout/
        │   └── best_DenseNet121_BNN_mc_dropout_20250122.pth
        ├── DenseNet121_BNN_evidential/
        │   └── best_DenseNet121_BNN_evidential_20250122.pth
        └── ...
    """
    models_dir = Path(models_dir)
    found_models = []

    print(f"Searching for adaptive-trained models in: {models_dir}")
    print(f"{'=' * 80}\n")

    for subdir in models_dir.iterdir():
        if not subdir.is_dir():
            continue

        dir_name = subdir.name
        parts = dir_name.rsplit('_', 1)

        if len(parts) == 2:
            potential_model_name, mode = parts

            if mode not in ['baseline', 'mc_dropout', 'evidential']:
                for model_name in MODEL_CLASSES.keys():
                    if dir_name.startswith(model_name + '_'):
                        potential_model_name = model_name
                        mode = dir_name[len(model_name) + 1:]
                        break

            pth_files = list(subdir.glob('*.pth'))
            if not pth_files:
                continue

            def extract_date(filepath):
                stem = filepath.stem
                parts = stem.split('_')
                date_str = parts[-1]
                try:
                    return int(date_str)
                except ValueError:
                    return 0

            pth_files_sorted = sorted(pth_files, key=extract_date)
            pth_file = pth_files_sorted[-1]

            model_class = None
            if potential_model_name in MODEL_CLASSES:
                model_class = potential_model_name
            else:
                # Fall back to longest substring match to avoid 'ViT3D_BNN' matching 'SwinViT3D_BNN'
                matches = [c for c in MODEL_CLASSES if c in dir_name]
                if matches:
                    model_class = max(matches, key=len)

            if model_class is None:
                try:
                    ckpt = torch.load(pth_file, map_location='cpu', weights_only=False)
                    model_class = ckpt.get('model_class', 'Unknown')
                except:
                    print(f"⚠️  Skipping {dir_name}: Could not determine model class")
                    continue

            training_mode = mode

            try:
                ckpt = torch.load(pth_file, map_location='cpu', weights_only=False)
                training_mode = ckpt.get('training_mode', mode)
            except:
                pass

            model_info = {
                'path': str(pth_file),
                'model_class': model_class,
                'training_mode': training_mode,
                'dir_name': dir_name,
                'file_name': pth_file.name,
                'display_name': f"{model_class}_{training_mode}",
                'subdir': str(subdir)
            }

            found_models.append(model_info)
            print(f"✅ Found: {model_info['display_name']}")
            print(f"   Path: {pth_file}")
            print(f"   Mode: {training_mode}")
            print()

    if not found_models:
        print("❌ No models found!")
        print("\nExpected directory structure:")
        print("  saves/models/lidc_adaptive/")
        print("    ├── DenseNet121_BNN_baseline/")
        print("    ├── DenseNet121_BNN_mc_dropout/")
        print("    ├── DenseNet121_BNN_evidential/")
        print("    └── ...")

    return found_models


def _infer_num_classes_from_state_dict(state_dict):
    candidate_keys = [
        'fc.weight', 'classifier.weight', 'head.weight', 'linear.weight',
        'cls_head.weight', 'logits.weight', 'classification_head.0.weight',
        'vit.classification_head.0.weight'
    ]
    for key in candidate_keys:
        if key in state_dict and state_dict[key].ndim == 2:
            return int(state_dict[key].shape[0])
    for key, value in state_dict.items():
        if key.endswith('.weight') and value.ndim == 2:
            if 'classification_head' in key or 'cls_head' in key or 'logits' in key:
                return int(value.shape[0])
    for key, value in state_dict.items():
        if key.endswith('.weight') and value.ndim == 2:
            return int(value.shape[0])
    return None


def load_adaptive_model(checkpoint_path, model_class_name, device='cuda', num_classes=None):
    """
    Load model from adaptive training checkpoint.

    Automatically reads hyperparameters and configuration from checkpoint.
    """
    if model_class_name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model class: {model_class_name}")

    ModelClass = MODEL_CLASSES[model_class_name]
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    use_evidential = checkpoint.get('use_evidential', False)
    training_mode = checkpoint.get('training_mode', 'unknown')

    hyperparams = checkpoint.get('hyperparameters', {})
    dropout_rate = hyperparams.get('dropout_rate', 0.5)

    ckpt_state = checkpoint.get('model_state_dict', checkpoint)
    inferred_classes = _infer_num_classes_from_state_dict(ckpt_state) if isinstance(ckpt_state, dict) else None
    if num_classes is None:
        num_classes = checkpoint.get('num_classes', None)
    if inferred_classes is not None and num_classes is not None and inferred_classes != num_classes:
        print(f"   ⚠️  num_classes mismatch (checkpoint={inferred_classes}, requested={num_classes}). Using requested value.")
    if num_classes is None:
        num_classes = inferred_classes if inferred_classes is not None else 2

    print(f"   Model type: {'Evidential' if use_evidential else 'MC Dropout'}")
    print(f"   Training mode: {training_mode}")
    if hyperparams:
        print(f"   Hyperparameters loaded: {hyperparams}")

    model = ModelClass(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        use_evidential=use_evidential
    ).to(device)

    state_dict = ckpt_state
    if isinstance(state_dict, dict):
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            print(f"   ⚠️  State dict mismatch: {exc}")
            model_state = model.state_dict()
            filtered_state = {}
            skipped = []
            for key, value in state_dict.items():
                if key in model_state and model_state[key].shape == value.shape:
                    filtered_state[key] = value
                else:
                    skipped.append(key)
            missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)
            if skipped:
                print(f"   ⚠️  Skipped {len(skipped)} incompatible keys (e.g., {skipped[:3]})")
            if missing_keys:
                print(f"   ⚠️  Missing keys after load (e.g., {missing_keys[:3]})")
            if unexpected_keys:
                print(f"   ⚠️  Unexpected keys after load (e.g., {unexpected_keys[:3]})")
    else:
        model.load_state_dict(checkpoint)

    if 'model_state_dict' in checkpoint:
        training_info = {
            'epoch': checkpoint.get('epoch', 'unknown'),
            'val_acc': checkpoint.get('val_acc', None),
            'use_evidential': use_evidential,
            'training_mode': training_mode,
            'hyperparameters': hyperparams,
            'model_depth': checkpoint.get('model_config_depth', 'unknown'),
            'num_classes': num_classes
        }
    else:
        training_info = {
            'epoch': 'unknown',
            'val_acc': None,
            'use_evidential': use_evidential,
            'training_mode': training_mode,
            'hyperparameters': {},
            'model_depth': 'unknown',
            'num_classes': num_classes
        }

    return model, training_info


"""
Support Functions for Model Evaluation
======================================

Calibration metrics, uncertainty quality assessment, and visualization utilities.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
from scipy.stats import spearmanr


# ============================================================================
# TEMPERATURE CALIBRATION
# ============================================================================

def calibrate_temperature_on_val(model, val_loader, device, use_evidential=False, n_mc_samples=50):
    """Find optimal temperature using validation set with grid search + refinement."""
    print("\n" + "=" * 80)
    print("TEMPERATURE CALIBRATION")
    print("=" * 80)
    print(f"Mode: {'Evidential' if use_evidential else 'MC Dropout'}")
    print("Calibrating on validation set...")

    all_logits = []
    all_labels = []

    with torch.no_grad():
        if use_evidential:
            model.eval()
            for inputs, labels in tqdm(val_loader, desc="Collecting val predictions", leave=False):
                inputs = inputs.to(device)
                evidence = model(inputs)
                # Guard against NaN/Inf from unstable evidential training
                evidence = torch.nan_to_num(evidence, nan=0.0, posinf=1e6, neginf=0.0)
                evidence = evidence.clamp(min=0.0)
                alpha = evidence + 1.0
                logits = torch.log(alpha.clamp(min=1e-10))
                all_logits.append(logits.cpu())
                all_labels.append(labels)
        else:
            model.train()
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()

            for inputs, labels in tqdm(val_loader, desc="Collecting val predictions", leave=False):
                inputs = inputs.to(device)
                preds = []
                for _ in range(n_mc_samples):
                    logits_sample = model(inputs)
                    preds.append(logits_sample)
                logits = torch.stack(preds).mean(dim=0)
                all_logits.append(logits.cpu())
                all_labels.append(labels)

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    print(f"Collected {len(all_labels)} validation samples")

    # Compute metrics before calibration
    ece_before = compute_ece_from_logits(all_logits, all_labels, temperature=1.0)
    brier_before = compute_brier_score_from_logits(all_logits, all_labels, temperature=1.0)

    # STEP 1: Coarse grid search
    print("Step 1: Grid search for temperature...")
    temp_candidates = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    best_ece = float('inf')
    best_temp_grid = 1.0

    grid_results = []
    for T in temp_candidates:
        ece = compute_ece_from_logits(all_logits, all_labels, temperature=T)
        grid_results.append((T, ece))
        if ece < best_ece:
            best_ece = ece
            best_temp_grid = T

    print(f"  Best grid temperature: {best_temp_grid:.2f} (ECE: {best_ece:.4f})")

    # STEP 2: Fine-tuning around best grid point
    print("Step 2: Fine-tuning temperature...")

    def eval_temperature(T_arr):
        # T_arr is a numpy array from scipy, take scalar and cast to float
        T = float(T_arr[0]) if isinstance(T_arr, (np.ndarray, list, tuple)) else float(T_arr)
        ece = compute_ece_from_logits(all_logits, all_labels, temperature=T)
        return ece

    result = minimize(
        eval_temperature,
        x0=np.array([best_temp_grid], dtype=np.float64),
        bounds=[(0.1, 10.0)],
        method='L-BFGS-B',
        options={'maxiter': 50}
    )
    optimal_T = float(result.x[0])
    ece_after = compute_ece_from_logits(all_logits, all_labels, temperature=optimal_T)
    brier_after = compute_brier_score_from_logits(all_logits, all_labels, temperature=optimal_T)

    print(f"\n{'=' * 80}")
    print("CALIBRATION RESULTS")
    print("=" * 80)
    print(f"Optimal Temperature: {optimal_T:.4f}")
    print("\nCalibration Improvement:")
    print(f"  ECE before:  {ece_before:.4f}")
    print(f"  ECE after:   {ece_after:.4f}")
    print(f"  Brier before: {brier_before:.4f}")
    print(f"  Brier after:  {brier_after:.4f}")
    improvement_pct = (ece_before - ece_after) / ece_before * 100 if ece_before > 0 else 0
    print(f"  ECE Improvement: {improvement_pct:.1f}%")
    print("=" * 80 + "\n")

    calibration_info = {
        'grid_results': grid_results,
        'optimal_T': optimal_T,
        'ece_before': ece_before,
        'ece_after': ece_after,
        'brier_before': brier_before,
        'brier_after': brier_after
    }

    return optimal_T, ece_before, ece_after, brier_before, brier_after, calibration_info


def compute_ece_from_logits(logits, labels, temperature=1.0, n_bins=15):
    """Compute Expected Calibration Error from logits."""
    # Ensure logits and labels are tensors
    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels)

    # Ensure float tensor
    logits = logits.float()
    labels = labels.long()

    scaled_logits = logits / float(temperature)
    probs = F.softmax(scaled_logits, dim=-1)

    confidences, predictions = torch.max(probs, 1)
    accuracies = predictions.eq(labels)

    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) * (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()

        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].float().mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece.item()


def compute_brier_score_from_logits(logits, labels, temperature=1.0):
    """Compute Brier score from logits."""
    scaled_logits = logits / temperature
    probs = F.softmax(scaled_logits, dim=-1)

    one_hot = F.one_hot(labels, num_classes=probs.shape[1]).float()
    brier = torch.mean(torch.sum((probs - one_hot) ** 2, dim=1))
    return brier.item()


def get_calibrated_predictions(model, inputs, temperature, use_evidential=False, n_mc_samples=50,
                               return_mc_samples=False):
    """Get predictions with temperature calibration."""
    with torch.no_grad():
        if use_evidential:
            model.eval()
            evidence = model(inputs)

            # Guard against NaN/Inf from unstable evidential training
            evidence = torch.nan_to_num(evidence, nan=0.0, posinf=1e6, neginf=0.0)
            evidence = evidence.clamp(min=0.0)  # evidence must be non-negative (post-ReLU)

            alpha = evidence + 1.0  # Dirichlet concentrations, always >= 1

            # calibrate_temperature_on_val stores logits = log(alpha) and finds
            # T by minimising ECE of softmax(log(alpha) / T).
            # We MUST use the exact same formula here so the calibrated T
            # actually affects the output probabilities.
            # Note: dividing alpha/T then normalising cancels T completely,
            # so that approach does NOT calibrate anything.
            logits = torch.log(alpha.clamp(min=1e-10))
            calibrated_probs = F.softmax(logits / temperature, dim=-1)

            # Final NaN guard: if probs are still NaN (degenerate model),
            # fall back to uniform distribution so downstream metrics don't crash
            if torch.isnan(calibrated_probs).any():
                calibrated_probs = torch.full_like(calibrated_probs, 1.0 / calibrated_probs.size(1))

            # Uncertainty from the raw Dirichlet (independent of calibration T)
            S = alpha.sum(dim=1, keepdim=True)
            epistemic = (alpha.size(1) / S).squeeze(-1)
            variance = alpha * (S - alpha) / (S ** 2 * (S + 1))
            aleatoric = variance.sum(dim=1).sqrt()
            total = epistemic + aleatoric
            mc_predictions = None

        else:
            model.train()
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()

            predictions = []
            for _ in range(n_mc_samples):
                logits = model(inputs)
                scaled_logits = logits / temperature
                probs = F.softmax(scaled_logits, dim=-1)
                predictions.append(probs)

            predictions = torch.stack(predictions)
            calibrated_probs = predictions.mean(dim=0)
            epistemic = predictions.var(dim=0).sum(dim=-1).sqrt()
            aleatoric = epistemic
            total = epistemic
            mc_predictions = predictions if return_mc_samples else None

    return calibrated_probs, epistemic, aleatoric, total, mc_predictions


# ============================================================================
# ADDITIONAL METRICS
# ============================================================================

def compute_per_class_metrics(labels, predictions, predicted_labels):
    """Compute per-class precision, recall, F1."""
    cm = confusion_matrix(labels, predicted_labels)
    report = classification_report(labels, predicted_labels, output_dict=True, zero_division=0)

    per_class = {}
    for class_id in np.unique(labels):
        class_key = str(class_id)
        if class_key in report:
            per_class[f'class_{class_id}'] = {
                'precision': report[class_key]['precision'],
                'recall': report[class_key]['recall'],
                'f1': report[class_key]['f1-score'],
                'support': report[class_key]['support']
            }

    return per_class, cm


def compute_confidence_metrics(predictions, labels):
    """Compute metrics related to prediction confidence."""
    confidences, predicted_labels = torch.max(predictions, 1)

    avg_confidence = confidences.mean().item()

    correct_mask = (predicted_labels == labels)
    avg_conf_correct = confidences[correct_mask].mean().item() if correct_mask.sum() > 0 else 0.0
    avg_conf_incorrect = confidences[~correct_mask].mean().item() if (~correct_mask).sum() > 0 else 0.0

    return {
        'avg_confidence': avg_confidence,
        'avg_confidence_correct': avg_conf_correct,
        'avg_confidence_incorrect': avg_conf_incorrect,
        'confidence_gap': avg_conf_correct - avg_conf_incorrect
    }


def compute_uncertainty_quality_metrics(total_unc, labels, predicted_labels):
    """Compute metrics that assess uncertainty quality."""
    errors = (predicted_labels != labels).astype(int)

    unc_error_corr = np.corrcoef(total_unc, errors)[0, 1]

    try:
        spearman_rho, spearman_p = spearmanr(total_unc, errors)
    except Exception:
        spearman_rho, spearman_p = None, None

    try:
        auroc_error = roc_auc_score(errors, total_unc)
    except:
        auroc_error = None

    correct_mask = (errors == 0)
    avg_unc_correct = total_unc[correct_mask].mean() if correct_mask.sum() > 0 else 0.0
    avg_unc_incorrect = total_unc[~correct_mask].mean() if (~correct_mask).sum() > 0 else 0.0

    return {
        'unc_error_correlation': unc_error_corr,
        'unc_error_spearman': spearman_rho,
        'unc_error_spearman_p': spearman_p,
        'auroc_error_detection': auroc_error,
        'avg_unc_correct': avg_unc_correct,
        'avg_unc_incorrect': avg_unc_incorrect,
        'uncertainty_separation': avg_unc_incorrect - avg_unc_correct
    }


def compute_predictive_entropy(probs, eps=1e-12):
    """Compute predictive entropy from class probabilities."""
    if torch.is_tensor(probs):
        probs = probs.detach().cpu().numpy()
    probs = np.clip(probs, eps, 1.0)
    return -np.sum(probs * np.log(probs), axis=1)


def get_reliability_diagram_data(predictions, labels, n_bins=10):
    """Compute data for reliability diagram."""
    confidences, predicted_labels = torch.max(predictions, 1)
    accuracies = predicted_labels.eq(labels)

    confidences = confidences.numpy()
    accuracies = accuracies.numpy()

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    bin_accs = []
    bin_confs = []
    bin_counts = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) * (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            count_in_bin = in_bin.sum()
        else:
            accuracy_in_bin = 0.0
            avg_confidence_in_bin = (bin_lower + bin_upper) / 2
            count_in_bin = 0

        bin_accs.append(accuracy_in_bin)
        bin_confs.append(avg_confidence_in_bin)
        bin_counts.append(count_in_bin)

    return np.array(bin_confs), np.array(bin_accs), np.array(bin_counts)


# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_reliability_diagram(results_before, results_after, save_path):
    """Plot reliability diagram comparing before/after calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (results, title) in enumerate([
        (results_before, 'Before Calibration'),
        (results_after, f'After Calibration (T={results_after["temperature"]:.3f})')
    ]):
        predictions = torch.tensor(results['predictions'])
        labels = torch.tensor(results['labels'])

        bin_confs, bin_accs, bin_counts = get_reliability_diagram_data(predictions, labels, n_bins=10)

        ax = axes[idx]

        # Plot bars
        bars = ax.bar(bin_confs, bin_accs, width=0.08, alpha=0.7,
                      edgecolor='black', linewidth=1.5, label='Accuracy')

        # Color bars by count
        norm = plt.Normalize(vmin=bin_counts.min(), vmax=bin_counts.max())
        colors = plt.cm.Blues(norm(bin_counts))
        for bar, color in zip(bars, colors):
            bar.set_facecolor(color)

        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Calibration')

        # Gap lines
        for conf, acc in zip(bin_confs, bin_accs):
            ax.plot([conf, conf], [conf, acc], 'gray', linewidth=1, alpha=0.5)

        ax.set_xlabel('Confidence', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title(f'{title}\nECE = {results["metrics"]["ece"]:.4f}',
                     fontsize=13, fontweight='bold')
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved reliability diagram: {save_path}")


def plot_uncertainty_distributions(results_before, results_after, save_path):
    """Plot uncertainty distributions for correct vs incorrect predictions."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for row_idx, (results, title_prefix) in enumerate([
        (results_before, 'Before Calibration'),
        (results_after, f'After Calibration (T={results_after["temperature"]:.3f})')
    ]):
        total_unc = results['total_uncertainty']
        labels = results['labels']
        predicted = results['predicted_labels']

        correct_mask = (labels == predicted)
        unc_correct = total_unc[correct_mask]
        unc_incorrect = total_unc[~correct_mask]

        # Histogram
        ax = axes[row_idx, 0]
        ax.hist(unc_correct, bins=30, alpha=0.6, label='Correct', color='green', density=True)
        ax.hist(unc_incorrect, bins=30, alpha=0.6, label='Incorrect', color='red', density=True)
        ax.set_xlabel('Total Uncertainty', fontsize=11, fontweight='bold')
        ax.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax.set_title(f'{title_prefix} - Uncertainty Distribution', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Box plot
        ax = axes[row_idx, 1]
        data_to_plot = [unc_correct, unc_incorrect]
        box = ax.boxplot(data_to_plot, tick_labels=['Correct', 'Incorrect'], patch_artist=True)
        box['boxes'][0].set_facecolor('lightgreen')
        box['boxes'][1].set_facecolor('lightcoral')
        ax.set_ylabel('Total Uncertainty', fontsize=11, fontweight='bold')
        ax.set_title(f'{title_prefix} - Uncertainty by Correctness', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        # Add stats
        separation = results['metrics']['uncertainty_separation']
        correlation = results['metrics']['unc_error_correlation']
        ax.text(0.02, 0.98, f'Separation: {separation:.4f}\nCorrelation: {correlation:.4f}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved uncertainty distributions: {save_path}")


def plot_confusion_matrices(results_before, results_after, save_path, class_names=None):
    """Plot confusion matrices."""
    if class_names is None:
        class_names = ['Benign', 'Malignant']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (results, title) in enumerate([
        (results_before, 'Before Calibration'),
        (results_after, f'After Calibration (T={results_after["temperature"]:.3f})')
    ]):
        cm = results['confusion_matrix']

        # Normalize
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        ax = axes[idx]
        im = ax.imshow(cm_norm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax)

        if class_names is None or len(class_names) != cm.shape[0]:
            class_names = [f"Class {i}" for i in range(cm.shape[0])]

        ax.set(xticks=np.arange(cm.shape[1]),
               yticks=np.arange(cm.shape[0]),
               xticklabels=class_names,
               yticklabels=class_names,
               ylabel='True Label',
               xlabel='Predicted Label',
               title=f'{title}\nAcc = {results["metrics"]["accuracy"]:.4f}')

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add text annotations
        thresh = cm_norm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, f'{cm[i, j]}\n({cm_norm[i, j]:.2%})',
                        ha="center", va="center",
                        color="white" if cm_norm[i, j] > thresh else "black",
                        fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved confusion matrices: {save_path}")


def plot_temperature_search(calibration_info, save_path):
    """Plot temperature grid search results."""
    grid_results = calibration_info['grid_results']
    optimal_T = calibration_info['optimal_T']

    temps = [x[0] for x in grid_results]
    eces = [x[1] for x in grid_results]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(temps, eces, 'o-', linewidth=2, markersize=8, label='Grid Search')
    ax.axvline(optimal_T, color='red', linestyle='--', linewidth=2,
               label=f'Optimal T = {optimal_T:.3f}')
    ax.axhline(calibration_info['ece_after'], color='green', linestyle='--',
               linewidth=1.5, alpha=0.7, label=f'Final ECE = {calibration_info["ece_after"]:.4f}')

    ax.set_xlabel('Temperature', fontsize=12, fontweight='bold')
    ax.set_ylabel('Expected Calibration Error (ECE)', fontsize=12, fontweight='bold')
    ax.set_title('Temperature Calibration Search', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved temperature search plot: {save_path}")


def plot_roc_curve(results_after, save_path):
    """Plot ROC curve for binary classification."""
    if results_after['predictions'].shape[1] != 2:
        return  # Only for binary classification

    labels = results_after['labels']
    probs = results_after['predictions'][:, 1]  # Probability of positive class

    fpr, tpr, thresholds = roc_curve(labels, probs)
    auc_score = results_after['metrics']['auc']

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(fpr, tpr, linewidth=2.5, label=f'ROC Curve (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')

    ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    ax.set_title('ROC Curve (After Calibration)', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved ROC curve: {save_path}")


def plot_epistemic_vs_aleatoric(results_after, save_path):
    """Scatter plot of epistemic vs aleatoric uncertainty."""
    epistemic = results_after['epistemic_uncertainty']
    aleatoric = results_after['aleatoric_uncertainty']
    labels = results_after['labels']
    predicted = results_after['predicted_labels']

    correct_mask = (labels == predicted)

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(epistemic[correct_mask], aleatoric[correct_mask],
               alpha=0.5, s=30, c='green', label='Correct', edgecolors='k', linewidths=0.5)
    ax.scatter(epistemic[~correct_mask], aleatoric[~correct_mask],
               alpha=0.7, s=30, c='red', label='Incorrect', edgecolors='k', linewidths=0.5)

    ax.set_xlabel('Epistemic Uncertainty', fontsize=12, fontweight='bold')
    ax.set_ylabel('Aleatoric Uncertainty', fontsize=12, fontweight='bold')
    ax.set_title('Epistemic vs Aleatoric Uncertainty', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved epistemic vs aleatoric plot: {save_path}")


def _error_rate_by_uncertainty_quantile(total_unc, labels, predicted_labels, n_bins=10):
    """Compute error rates by uncertainty quantiles (equal-sized bins)."""
    errors = (predicted_labels != labels).astype(float)
    order = np.argsort(total_unc)
    bins = np.array_split(order, n_bins)

    quantile_ids = []
    error_rates = []
    avg_uncertainties = []

    for idx, bin_idx in enumerate(bins, start=1):
        if len(bin_idx) == 0:
            continue
        bin_errors = errors[bin_idx]
        quantile_ids.append(idx)
        error_rates.append(bin_errors.mean())
        avg_uncertainties.append(total_unc[bin_idx].mean())

    return np.array(quantile_ids), np.array(error_rates), np.array(avg_uncertainties)


def compute_error_rate_by_uncertainty_quantile(total_unc, labels, predicted_labels, n_bins=10):
    """Return error-rate statistics across uncertainty quantiles."""
    q_ids, error_rates, avg_unc = _error_rate_by_uncertainty_quantile(
        total_unc, labels, predicted_labels, n_bins=n_bins
    )
    top_error = error_rates[-1] if len(error_rates) else None
    bottom_error = error_rates[0] if len(error_rates) else None
    return {
        'quantile_ids': q_ids,
        'error_rates': error_rates,
        'avg_uncertainty': avg_unc,
        'error_rate_top_quantile': top_error,
        'error_rate_bottom_quantile': bottom_error
    }


def plot_error_rate_by_uncertainty_quantile(results_before, results_after, save_path, n_bins=10):
    """Plot error rate across uncertainty quantiles (deciles by default)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for results, label, color in [
        (results_before, 'Before Calibration', 'tab:blue'),
        (results_after, 'After Calibration', 'tab:orange')
    ]:
        total_unc = results['total_uncertainty']
        labels = results['labels']
        predicted = results['predicted_labels']

        q_ids, error_rates, _ = _error_rate_by_uncertainty_quantile(
            total_unc, labels, predicted, n_bins=n_bins
        )

        ax.plot(q_ids, error_rates, marker='o', linewidth=2.0, color=color, label=label)

    ax.set_xlabel('Uncertainty Quantile (1=lowest, 10=highest)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Error Rate', fontsize=11, fontweight='bold')
    ax.set_title('Error Rate by Uncertainty Quantile', fontsize=12, fontweight='bold')
    ax.set_xticks(np.arange(1, n_bins + 1))
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved uncertainty quantile error-rate plot: {save_path}")


def generate_all_plots(results_before, results_after, calibration_info, save_dir):
    """Generate all evaluation plots."""
    print("\nGenerating evaluation plots...")
    os.makedirs(save_dir, exist_ok=True)

    plot_reliability_diagram(results_before, results_after,
                             os.path.join(save_dir, 'reliability_diagram.png'))

    plot_uncertainty_distributions(results_before, results_after,
                                   os.path.join(save_dir, 'uncertainty_distributions.png'))

    plot_error_rate_by_uncertainty_quantile(results_before, results_after,
                                            os.path.join(save_dir, 'uncertainty_error_rate_quantiles.png'))

    plot_confusion_matrices(results_before, results_after,
                            os.path.join(save_dir, 'confusion_matrices.png'))

    plot_temperature_search(calibration_info,
                            os.path.join(save_dir, 'temperature_search.png'))

    plot_roc_curve(results_after,
                   os.path.join(save_dir, 'roc_curve.png'))

    plot_epistemic_vs_aleatoric(results_after,
                                os.path.join(save_dir, 'epistemic_vs_aleatoric.png'))

    print("✓ All plots generated successfully!\n")


def compute_class_weights_from_dataset(dataset, num_classes, device):
    import torch
    labels = []
    for i in range(len(dataset)):
        _, y = dataset[i]
        if torch.is_tensor(y):
            y = int(y.item())
        labels.append(y)
    labels = torch.tensor(labels)
    class_counts = torch.bincount(labels, minlength=num_classes).float()
    weights = 1.0 / (class_counts + 1e-6)
    weights = weights * (num_classes / weights.sum())  # normalize
    return weights.to(device)
