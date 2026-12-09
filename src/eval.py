"""
Test-set evaluation with temperature calibration and bootstrap confidence intervals.

For each checkpoint in --models_dir:
  1. Calibrate temperature on the validation set (minimises ECE via L-BFGS-B)
  2. Evaluate on the test set (before and after calibration)
  3. Compute 95% bootstrap CIs for accuracy, F1, AUC, ECE, AUROC-error-detection
  4. Save calibration_results.pkl, evaluation_report.txt, and plots per model

Usage:
    python -m src.eval --dataset nodulemnist
    python -m src.eval --dataset lidc --lidc_cache_dir ./cache
"""

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm
import pickle

from src.support_functions import calibrate_temperature_on_val, get_calibrated_predictions, compute_per_class_metrics, \
    compute_confidence_metrics, compute_uncertainty_quality_metrics, generate_all_plots, find_adaptive_trained_models, \
    load_adaptive_model, compute_predictive_entropy, compute_error_rate_by_uncertainty_quantile
from src.utils.uq_utils import compute_ece, compute_mce, compute_aurc, compute_referral_accuracy_at_thresholds
import argparse
import pandas as pd
import numpy as np
from src.models.DenseNet121_BNN import DenseNet121_BNN
from src.models.DenseNet169_BNN import DenseNet169_BNN
from src.models.ResNet18 import ResNet18_3D
from src.models.ResNet18_BNN_3D import ResNet18_BNN_3D
from src.models.ResNet50 import ResNet50_3D
from src.models.ResNet50_BNN_3D import ResNet50_BNN_3D
from src.models.EfficientNet3D_BNN import EfficientNet3D_BNN
from src.models.DenseNet121_3D import DenseNet121_3D
from src.models.ViT3D_BNN import ViT3D_BNN
from src.models.SwinViT3D_BNN import SwinViT3D_BNN
import torch
import warnings

warnings.filterwarnings('ignore')


# Model registry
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


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_single_mode(model, test_loader, device, n_samples, temperature, use_evidential, mode_name,
                         uncertainty_metric='auto'):
    """Evaluate model in a single mode (calibrated or uncalibrated)."""
    all_predictions = []
    all_labels = []
    all_epistemic_unc = []
    all_aleatoric_unc = []
    all_total_unc = []

    print(f"Running inference ({mode_name}, T={temperature:.4f})...")

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Evaluating", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)

            need_mc = (not use_evidential) and (uncertainty_metric == 'mutual_info')
            probs, epistemic, aleatoric, total_unc, mc_probs = get_calibrated_predictions(
                model, inputs, temperature, use_evidential, n_samples, return_mc_samples=need_mc
            )

            if uncertainty_metric == 'mutual_info' and (not use_evidential):
                if mc_probs is not None:
                    pred_entropy = compute_predictive_entropy(probs)
                    sample_entropies = []
                    for sample_probs in mc_probs:
                        sample_entropies.append(compute_predictive_entropy(sample_probs))
                    mean_entropy = np.mean(np.stack(sample_entropies, axis=0), axis=0)
                    mi = pred_entropy - mean_entropy
                    total_unc = torch.from_numpy(mi)

            all_predictions.append(probs.cpu())
            all_labels.append(labels.cpu())
            all_epistemic_unc.append(epistemic.cpu())
            all_aleatoric_unc.append(aleatoric.cpu())
            all_total_unc.append(total_unc.cpu())

    predictions = torch.cat(all_predictions)
    labels = torch.cat(all_labels)
    epistemic_unc = torch.cat(all_epistemic_unc)
    aleatoric_unc = torch.cat(all_aleatoric_unc)
    total_unc = torch.cat(all_total_unc)

    # Guard: if any predictions are NaN (degenerate evidential model), replace
    # with uniform so metrics degrade gracefully rather than crashing
    if torch.isnan(predictions).any():
        print(f"  ⚠️  WARNING: NaN predictions detected — model may be degenerate. "
              f"Replacing with uniform ({predictions.shape[1]} classes).")
        predictions = torch.nan_to_num(predictions, nan=1.0 / predictions.shape[1])
    if torch.isnan(total_unc).any():
        total_unc = torch.nan_to_num(total_unc, nan=0.0)

    uncertainty_source = 'variance'
    if uncertainty_metric == 'entropy':
        entropy_unc = compute_predictive_entropy(predictions)
        total_unc = torch.from_numpy(entropy_unc)
        uncertainty_source = 'entropy'
    elif uncertainty_metric == 'mutual_info' and not use_evidential:
        if torch.std(total_unc) == 0:
            entropy_unc = compute_predictive_entropy(predictions)
            total_unc = torch.from_numpy(entropy_unc)
            uncertainty_source = 'entropy'
        else:
            uncertainty_source = 'mutual_info'
    elif uncertainty_metric == 'auto' and torch.std(total_unc) == 0:
        entropy_unc = compute_predictive_entropy(predictions)
        total_unc = torch.from_numpy(entropy_unc)
        uncertainty_source = 'entropy'

    predicted_labels = predictions.argmax(dim=1)

    pred_np = predictions.numpy()
    labels_np = labels.numpy()
    predicted_labels_np = predicted_labels.numpy()

    # Core metrics
    accuracy = accuracy_score(labels_np, predicted_labels_np)
    precision = precision_score(labels_np, predicted_labels_np, average='weighted', zero_division=0)
    recall = recall_score(labels_np, predicted_labels_np, average='weighted', zero_division=0)
    f1 = f1_score(labels_np, predicted_labels_np, average='weighted', zero_division=0)

    if predictions.shape[1] == 2:
        auc = roc_auc_score(labels_np, pred_np[:, 1])
    else:
        try:
            auc = roc_auc_score(labels_np, pred_np, multi_class='ovr', average='macro')
        except ValueError:
            auc = None

    # Calibration metrics
    ece, _ = compute_ece(predictions, labels, n_bins=10)
    mce = compute_mce(predictions, labels, n_bins=10)
    # predictions are already softmax probabilities — compute Brier directly.
    # Do NOT re-apply softmax via compute_brier_score_from_logits.
    labels_long = labels.long()
    labels_onehot = torch.zeros_like(predictions)
    labels_onehot.scatter_(1, labels_long.unsqueeze(1), 1.0)
    brier = torch.mean(torch.sum((predictions - labels_onehot) ** 2, dim=1)).item()

    # Per-class metrics
    per_class_metrics, confusion_mat = compute_per_class_metrics(
        labels_np, pred_np, predicted_labels_np
    )

    # Confidence metrics
    confidence_metrics = compute_confidence_metrics(predictions, labels)

    # Uncertainty quality metrics
    uncertainty_metrics = compute_uncertainty_quality_metrics(
        total_unc.numpy(), labels_np, predicted_labels_np
    )

    quantile_stats = compute_error_rate_by_uncertainty_quantile(
        total_unc.numpy(), labels_np, predicted_labels_np, n_bins=10
    )

    aurc = compute_aurc(total_unc.numpy(), labels_np, predicted_labels_np)
    referral_stats = compute_referral_accuracy_at_thresholds(
        total_unc.numpy(), labels_np, predicted_labels_np, thresholds=(0.1, 0.2, 0.3)
    )

    print(f"\n{mode_name.upper()} Results:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    if auc:
        print(f"  AUC:       {auc:.4f}")
    print(f"  ECE:       {ece:.4f}")
    print(f"  MCE:       {mce:.4f}")
    print(f"  Brier:     {brier:.4f}")
    print(f"  Unc-Err Corr: {uncertainty_metrics['unc_error_correlation']:.4f}")
    if uncertainty_metrics.get('unc_error_spearman') is not None:
        print(f"  Unc-Err Spearman: {uncertainty_metrics['unc_error_spearman']:.4f}")
    if quantile_stats.get('error_rate_top_quantile') is not None:
        print(f"  ErrRate@TopDecile: {quantile_stats['error_rate_top_quantile']:.4f}")
    if uncertainty_metrics['auroc_error_detection']:
        print(f"  AUROC (Error): {uncertainty_metrics['auroc_error_detection']:.4f}")
    print(f"  AURC:          {aurc:.4f}")
    for thresh in (10, 20, 30):
        key = f'referral_acc_{thresh}'
        print(f"  Acc@{thresh}%referral: {referral_stats[key]:.4f}")

    results = {
        'predictions': predictions.numpy(),
        'labels': labels.numpy(),
        'predicted_labels': predicted_labels.numpy(),
        'epistemic_uncertainty': epistemic_unc.numpy(),
        'aleatoric_uncertainty': aleatoric_unc.numpy(),
        'total_uncertainty': total_unc.numpy(),
        'temperature': temperature,
        'confusion_matrix': confusion_mat,
        'metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'ece': ece,
            'mce': mce,
            'brier_score': brier,
            'use_evidential': use_evidential,
            'uncertainty_source': uncertainty_source,
            **confidence_metrics,
            **uncertainty_metrics,
            **quantile_stats,
            'aurc': aurc,
            **referral_stats,
            'per_class': per_class_metrics
        }
    }

    return results


def _bootstrap_ci(results: dict, n_bootstrap: int = 1000, ci: float = 0.95) -> dict:
    """Compute bootstrap confidence intervals for key metrics from test-set results.

    Resamples the test predictions N times (with replacement) and computes the
    given percentile interval. Uses a fixed seed so the CIs are reproducible.

    Returns a flat dict: {metric}_ci_low, {metric}_ci_high for each metric.
    """
    preds = results['predictions']           # (N, C) float32 probabilities
    labels = results['labels']               # (N,)   int
    unc = results['total_uncertainty']       # (N,)   float — model uncertainty
    N = len(labels)
    alpha = (1 - ci) / 2

    keys = ['accuracy', 'f1', 'ece', 'auc', 'auroc_error_detection']
    samples = {k: [] for k in keys}

    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.randint(0, N, size=N)
        p = preds[idx]
        l = labels[idx]
        u = unc[idx]
        pred_l = p.argmax(axis=1)

        samples['accuracy'].append(accuracy_score(l, pred_l))
        samples['f1'].append(f1_score(l, pred_l, average='weighted', zero_division=0))

        ece_val, _ = compute_ece(torch.from_numpy(p), torch.from_numpy(l.astype(np.int64)), n_bins=10)
        samples['ece'].append(ece_val)

        if preds.shape[1] == 2:
            try:
                samples['auc'].append(roc_auc_score(l, p[:, 1]))
            except ValueError:
                samples['auc'].append(np.nan)
        else:
            try:
                samples['auc'].append(
                    roc_auc_score(l, p, multi_class='ovr', average='macro')
                )
            except ValueError:
                samples['auc'].append(np.nan)

        errors = (pred_l != l).astype(float)
        if errors.std() > 0 and u.std() > 0:
            try:
                samples['auroc_error_detection'].append(roc_auc_score(errors, u))
            except ValueError:
                samples['auroc_error_detection'].append(np.nan)

    ci_dict = {}
    for metric, vals in samples.items():
        valid = [v for v in vals if not np.isnan(v)]
        if len(valid) > 10:
            ci_dict[f'{metric}_ci_low']  = float(np.percentile(valid, alpha * 100))
            ci_dict[f'{metric}_ci_high'] = float(np.percentile(valid, (1 - alpha) * 100))
            ci_dict[f'{metric}_ci_mean'] = float(np.mean(valid))
    return ci_dict


def evaluate_bnn_with_calibration(
    model,
    val_loader,
    test_loader,
    device='cuda',
    n_samples=50,
    save_dir='./results',
    use_evidential=False,
    training_mode=None,
    uncertainty_metric='auto'
):
    """Comprehensive evaluation with temperature calibration."""
    os.makedirs(save_dir, exist_ok=True)

    if training_mode == 'evidential' or use_evidential:
        mode_str = "EVIDENTIAL"
    elif training_mode == 'mc_dropout':
        mode_str = "MC DROPOUT"
    elif training_mode:
        mode_str = training_mode.replace('_', ' ').upper()
    else:
        mode_str = "STANDARD"

    optimal_temp, val_ece_before, val_ece_after, val_brier_before, val_brier_after, calibration_info = \
        calibrate_temperature_on_val(model, val_loader, device, use_evidential, n_samples)

    print("\n" + "=" * 80)
    print(f"{mode_str} EVALUATION (BEFORE CALIBRATION)")
    print("=" * 80 + "\n")

    results_uncalibrated = evaluate_single_mode(
        model, test_loader, device, n_samples,
        temperature=1.0, use_evidential=use_evidential,
        mode_name="uncalibrated",
        uncertainty_metric=uncertainty_metric
    )

    print("\n" + "=" * 80)
    print(f"{mode_str} EVALUATION (AFTER CALIBRATION, T={optimal_temp:.4f})")
    print("=" * 80 + "\n")

    results_calibrated = evaluate_single_mode(
        model, test_loader, device, n_samples,
        temperature=optimal_temp, use_evidential=use_evidential,
        mode_name="calibrated",
        uncertainty_metric=uncertainty_metric
    )

    print("\n" + "=" * 80)
    print("CALIBRATION IMPACT ON TEST SET")
    print("=" * 80)

    print("\nAccuracy:")
    print(f"  Before: {results_uncalibrated['metrics']['accuracy']:.4f}")
    print(f"  After:  {results_calibrated['metrics']['accuracy']:.4f}")

    print("\nECE (Calibration):")
    print(f"  Before: {results_uncalibrated['metrics']['ece']:.4f}")
    print(f"  After:  {results_calibrated['metrics']['ece']:.4f}")
    ece_improvement = (
        results_uncalibrated['metrics']['ece']
        - results_calibrated['metrics']['ece']
    ) / results_uncalibrated['metrics']['ece'] * 100 if results_uncalibrated['metrics']['ece'] > 0 else 0
    print(f"  Improvement: {ece_improvement:.1f}%")

    print("\nBrier Score:")
    print(f"  Before: {results_uncalibrated['metrics']['brier_score']:.4f}")
    print(f"  After:  {results_calibrated['metrics']['brier_score']:.4f}")

    print("\nComputing 95% bootstrap confidence intervals (n=1000)...")
    bootstrap_ci = _bootstrap_ci(results_calibrated, n_bootstrap=1000, ci=0.95)
    m = results_calibrated['metrics']
    for metric in ['accuracy', 'f1', 'ece', 'auc', 'auroc_error_detection']:
        lo = bootstrap_ci.get(f'{metric}_ci_low')
        hi = bootstrap_ci.get(f'{metric}_ci_high')
        if lo is not None:
            point = m.get(metric)
            point_str = f"{point:.4f}  " if point is not None else "N/A    "
            print(f"  {metric:25s}: {point_str}  95% CI [{lo:.4f}, {hi:.4f}]")

    # Generate all plots
    generate_all_plots(results_uncalibrated, results_calibrated, calibration_info, save_dir)

    calibration_summary = {
        'optimal_temperature': optimal_temp,
        'val_ece_before': val_ece_before,
        'val_ece_after': val_ece_after,
        'val_brier_before': val_brier_before,
        'val_brier_after': val_brier_after,
        'calibration_info': calibration_info,
        'test_results_uncalibrated': results_uncalibrated,
        'test_results_calibrated': results_calibrated,
        'bootstrap_ci': bootstrap_ci,
        'improvements': {
            'ece_improvement_pct': ece_improvement,
            'ece_absolute': results_uncalibrated['metrics']['ece']
                             - results_calibrated['metrics']['ece'],
        }
    }

    with open(os.path.join(save_dir, 'calibration_results.pkl'), 'wb') as f:
        pickle.dump(calibration_summary, f)

    save_calibration_report(calibration_summary, save_dir)

    print(f"\n✅ Results saved to {save_dir}")
    print("=" * 80 + "\n")

    return calibration_summary


def save_calibration_report(calibration_summary, save_dir):
    """Save detailed calibration report."""
    report_path = os.path.join(save_dir, 'evaluation_report.txt')

    def _format_metric(value):
        if isinstance(value, (int, float)):
            return f"{value:.4f}"
        return str(value)

    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("EVALUATION REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write("TEMPERATURE CALIBRATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Optimal Temperature: {calibration_summary['optimal_temperature']:.4f}\n\n")

        f.write("VALIDATION SET\n")
        f.write("-" * 80 + "\n")
        f.write(f"ECE before:   {calibration_summary['val_ece_before']:.4f}\n")
        f.write(f"ECE after:    {calibration_summary['val_ece_after']:.4f}\n")
        f.write(f"Brier before: {calibration_summary['val_brier_before']:.4f}\n")
        f.write(f"Brier after:  {calibration_summary['val_brier_after']:.4f}\n\n")

        f.write("TEST SET - BEFORE CALIBRATION\n")
        f.write("-" * 80 + "\n")
        uncal = calibration_summary['test_results_uncalibrated']['metrics']
        for key, value in uncal.items():
            if key != 'per_class' and value is not None and not isinstance(value, dict):
                f.write(f"{key:30s}: {_format_metric(value)}\n")
        f.write("\n")

        f.write("TEST SET - AFTER CALIBRATION\n")
        f.write("-" * 80 + "\n")
        cal = calibration_summary['test_results_calibrated']['metrics']
        for key, value in cal.items():
            if key != 'per_class' and value is not None and not isinstance(value, dict):
                f.write(f"{key:30s}: {_format_metric(value)}\n")
        f.write("\n")

        # Per-class metrics
        if 'per_class' in cal:
            f.write("PER-CLASS METRICS (AFTER CALIBRATION)\n")
            f.write("-" * 80 + "\n")
            for class_name, class_metrics in cal['per_class'].items():
                f.write(f"\n{class_name}:\n")
                for metric, value in class_metrics.items():
                    f.write(f"  {metric}: {value:.4f}\n")

        ci = calibration_summary.get('bootstrap_ci', {})
        if ci:
            f.write("\n95% BOOTSTRAP CONFIDENCE INTERVALS (n=1000, seed=42)\n")
            f.write("-" * 80 + "\n")
            for metric in ['accuracy', 'f1', 'ece', 'auc', 'auroc_error_detection']:
                lo = ci.get(f'{metric}_ci_low')
                hi = ci.get(f'{metric}_ci_high')
                if lo is not None:
                    f.write(f"  {metric:30s}: [{lo:.4f}, {hi:.4f}]\n")


def create_comparison_summary(all_model_results, output_dir):
    """Create comparison summary table with enhanced metrics."""
    summary_data = []

    for model_info, calibration_results in all_model_results:
        metrics_before = calibration_results['test_results_uncalibrated']['metrics']
        metrics_after = calibration_results['test_results_calibrated']['metrics']

        ci = calibration_results.get('bootstrap_ci', {})
        row = {
            'Model': model_info['model_class'],
            'Mode': model_info['training_mode'],
            'Temp': calibration_results['optimal_temperature'],
            'Acc (Before)': metrics_before['accuracy'],
            'Acc (After)': metrics_after['accuracy'],
            'Acc CI Low': ci.get('accuracy_ci_low'),
            'Acc CI High': ci.get('accuracy_ci_high'),
            'ECE (Before)': metrics_before['ece'],
            'ECE (After)': metrics_after['ece'],
            'ECE CI Low': ci.get('ece_ci_low'),
            'ECE CI High': ci.get('ece_ci_high'),
            'MCE (Before)': metrics_before['mce'],
            'MCE (After)': metrics_after['mce'],
            'Brier (After)': metrics_after['brier_score'],
            'AUC': metrics_after.get('auc', None),
            'AUC CI Low': ci.get('auc_ci_low'),
            'AUC CI High': ci.get('auc_ci_high'),
            'F1': metrics_after['f1'],
            'F1 CI Low': ci.get('f1_ci_low'),
            'F1 CI High': ci.get('f1_ci_high'),
            'Unc-Err Corr': metrics_after.get('unc_error_correlation', None),
            'Unc-Err Spearman': metrics_after.get('unc_error_spearman', None),
            'ErrRate@TopDecile': metrics_after.get('error_rate_top_quantile', None),
            'AUROC(Error)': metrics_after.get('auroc_error_detection', None),
            'AUROC CI Low': ci.get('auroc_error_detection_ci_low'),
            'AUROC CI High': ci.get('auroc_error_detection_ci_high'),
            'Unc Source': metrics_after.get('uncertainty_source', None),
            'Conf Gap': metrics_after.get('confidence_gap', None),
        }
        summary_data.append(row)

    df = pd.DataFrame(summary_data)

    mode_order = {
        'baseline': 0,
        'mc_dropout': 1,
        'evidential': 2,
        'static_weights': 3,
        'calibration_aware': 4
    }
    df['mode_sort'] = df['Mode'].map(mode_order).fillna(99)
    df = df.sort_values(by=['Model', 'mode_sort'])
    df = df.drop('mode_sort', axis=1)
    df = df.reset_index(drop=True)

    csv_path = os.path.join(output_dir, 'evaluation_summary.csv')
    df.to_csv(csv_path, index=False)

    print("\n" + "=" * 100)
    print("EVALUATION SUMMARY")
    print("=" * 100)
    print(df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print("=" * 100 + "\n")

    return df


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained models on test set with temperature calibration')
    parser.add_argument('--dataset', required=True, choices=['nodulemnist', 'lidc'],
                        help='Dataset key')
    parser.add_argument('--models_dir', default=None, type=str,
                        help='Directory with checkpoint subdirectories (default: ./saves/train_models_{dataset})')
    parser.add_argument('--output_dir', default=None, type=str,
                        help='Directory to write per-model results (default: ./train_results_{dataset})')
    parser.add_argument('--n_samples', default=50, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--uncertainty_metric', default='auto', type=str,
                        choices=['auto', 'variance', 'entropy', 'mutual_info'])
    parser.add_argument('--lidc_cache_dir', default='./cache', type=str,
                        help='Root LIDC cache dir (train/val/test subdirs expected)')
    parser.add_argument('--spatial_size', default=48, type=int)
    args = parser.parse_args()

    models_dir = args.models_dir or f"./saves/train_models_{args.dataset}"
    output_dir = args.output_dir or f"./train_results_{args.dataset}"
    os.makedirs(output_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("\n" + "=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)
    print(f"  Device:     {device}")
    print(f"  Dataset:    {args.dataset}")
    print(f"  Models dir: {models_dir}")
    print(f"  Output dir: {output_dir}")
    print("=" * 80 + "\n")

    from src.train import load_splits, _safe_collate
    data_cfg = {}
    if args.dataset == 'lidc':
        data_cfg = {
            'lidc_cache_train': os.path.join(args.lidc_cache_dir, 'train'),
            'lidc_cache_val':   os.path.join(args.lidc_cache_dir, 'val'),
            'lidc_cache_test':  os.path.join(args.lidc_cache_dir, 'test'),
        }
    spatial_size = (args.spatial_size,) * 3 if args.spatial_size else None
    _, val_dataset, test_dataset, _ = load_splits(args.dataset, data_cfg, spatial_size)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=_safe_collate,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=_safe_collate,
    )
    print(f"Validation: {len(val_dataset)} samples")
    print(f"Test:       {len(test_dataset)} samples\n")

    models = find_adaptive_trained_models(models_dir)
    if not models:
        print("No models found — nothing to evaluate.")
        return
    print(f"Found {len(models)} models to evaluate\n")

    all_results = []
    for i, model_info in enumerate(models, 1):
        print(f"\n{'=' * 80}")
        print(f"[{i}/{len(models)}] {model_info['display_name']}")
        print(f"{'=' * 80}")
        try:
            model, train_info = load_adaptive_model(
                model_info['path'], model_info['model_class'], device
            )
            use_evidential = train_info.get('use_evidential', False)
            training_mode = train_info.get('training_mode', model_info.get('training_mode'))

            save_dir = os.path.join(output_dir, model_info['display_name'])
            calibration_results = evaluate_bnn_with_calibration(
                model=model,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                n_samples=args.n_samples,
                save_dir=save_dir,
                use_evidential=use_evidential,
                training_mode=training_mode,
                uncertainty_metric=args.uncertainty_metric,
            )
            all_results.append((model_info, calibration_results))
        except Exception as e:
            print(f"ERROR evaluating {model_info['display_name']}: {e}")
            import traceback
            traceback.print_exc()

    if all_results:
        create_comparison_summary(all_results, output_dir)

    print("\n" + "=" * 80)
    print(f"Evaluated {len(all_results)}/{len(models)} models successfully")
    print(f"Results saved to: {output_dir}")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()

