import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    precision_recall_curve, f1_score,
    precision_score, recall_score
)


# ============================================================================
# CALIBRATION METRICS
# ============================================================================

def compute_ece(predictions, labels, n_bins=10):
    """
    Expected Calibration Error (ECE)
    Measures calibration quality - lower is better
    """
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()

    confidences = np.max(predictions, axis=1)
    predicted_labels = np.argmax(predictions, axis=1)
    accuracies = (predicted_labels == labels).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidences, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    ece = 0.0
    bin_data = []

    for b in range(n_bins):
        mask = (bin_indices == b)
        if mask.sum() > 0:
            bin_confidence = confidences[mask].mean()
            bin_accuracy = accuracies[mask].mean()
            bin_size = mask.sum()

            ece += (bin_size / len(labels)) * abs(bin_confidence - bin_accuracy)

            bin_data.append({
                'bin': b,
                'confidence': bin_confidence,
                'accuracy': bin_accuracy,
                'size': bin_size
            })

    return ece, bin_data


def compute_mce(predictions, labels, n_bins=10):
    """
    Maximum Calibration Error (MCE)
    """
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()

    confidences = np.max(predictions, axis=1)
    predicted_labels = np.argmax(predictions, axis=1)
    accuracies = (predicted_labels == labels).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    bin_indices = np.digitize(confidences, bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    max_error = 0.0

    for b in range(n_bins):
        mask = (bin_indices == b)
        if mask.sum() > 0:
            bin_confidence = confidences[mask].mean()
            bin_accuracy = accuracies[mask].mean()
            error = abs(bin_confidence - bin_accuracy)
            max_error = max(max_error, error)

    return max_error


# ============================================================================
# RISK-COVERAGE METRICS
# ============================================================================

def compute_risk_coverage_curve(uncertainties, labels, predicted_labels, n_points=200):
    """Risk-coverage curve for selective prediction.

    Sort samples by uncertainty ascending (most confident first). At each
    coverage level c, the model predicts on the c-fraction with lowest
    uncertainty; risk = error rate on those samples.

    Returns:
        coverages: (n_points,) array from 1/N to 1.0
        risks:     (n_points,) array of error rates
    """
    if torch.is_tensor(uncertainties):
        uncertainties = uncertainties.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    if torch.is_tensor(predicted_labels):
        predicted_labels = predicted_labels.cpu().numpy()

    errors = (predicted_labels != labels).astype(float)
    n = len(errors)
    sorted_idx = np.argsort(uncertainties)
    sorted_errors = errors[sorted_idx]

    # Subsample to n_points evenly spaced coverage levels for efficiency
    ks = np.unique(np.round(np.linspace(1, n, min(n_points, n))).astype(int))
    coverages = ks / n
    risks = np.array([sorted_errors[:k].mean() for k in ks])

    return coverages, risks


def compute_aurc(uncertainties, labels, predicted_labels):
    """Area Under the Risk-Coverage Curve (AURC). Lower is better."""
    coverages, risks = compute_risk_coverage_curve(uncertainties, labels, predicted_labels)
    return float(np.trapz(risks, coverages))


def compute_referral_accuracy_at_thresholds(uncertainties, labels, predicted_labels,
                                             thresholds=(0.1, 0.2, 0.3)):
    """Accuracy after referring the top-k% most uncertain samples to an expert.

    Returns a dict: {'referral_acc_10': ..., 'referral_acc_20': ..., 'referral_acc_30': ...}
    """
    if torch.is_tensor(uncertainties):
        uncertainties = uncertainties.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    if torch.is_tensor(predicted_labels):
        predicted_labels = predicted_labels.cpu().numpy()

    n = len(labels)
    sorted_idx = np.argsort(uncertainties)  # most confident first
    result = {}
    for thresh in thresholds:
        n_kept = max(1, int(round(n * (1.0 - thresh))))
        kept_idx = sorted_idx[:n_kept]
        acc = float((predicted_labels[kept_idx] == labels[kept_idx]).mean())
        result[f'referral_acc_{int(thresh * 100)}'] = acc
    return result


