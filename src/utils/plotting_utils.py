import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    precision_recall_curve, f1_score,
    precision_score, recall_score
)
from src.utils.uq_utils import compute_ece, compute_mce
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from datetime import date
import numpy as np
import os

def plot_vit_logs(trainer, name, plot_path, **kwargs):
    # Get the training logs from the trainer
    plot_path = os.path.join(plot_path, "plots")
    training_logs = trainer.state.log_history

    # Extract loss, accuracy, etc. from the logs
    train_losses = [log['loss'] for log in training_logs if 'loss' in log]
    eval_losses = [log['eval_loss'] for log in training_logs if 'eval_loss' in log]
    eval_accuracies = [log['eval_accuracy'] for log in training_logs if 'eval_accuracy' in log]
    steps = [log['step'] for log in training_logs if 'loss' in log]

    # Plot training and evaluation loss
    plt.figure(figsize=(10, 5))

    # Plot training loss
    plt.plot(steps, train_losses, label='Training Loss')
    # Plot evaluation loss
    # Filter the steps where eval_loss is available
    eval_steps = [log['step'] for log in training_logs if 'eval_loss' in log]
    plt.plot(eval_steps, eval_losses, label='Evaluation Loss')

    plt.xlabel('Training Steps')
    plt.ylabel('Loss')
    plt.title('Training and Evaluation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plot_path, f"loss_plot_{name.split('/')[1]}_{date.today().strftime('%d-%m-%y')}_.png"))  # Save the plot as an image
    #plt.show()

    # If you have accuracy logged, you can plot that as well
    if eval_accuracies:
        plt.figure(figsize=(10, 5))
        plt.plot(steps, eval_accuracies, label='Evaluation Accuracy', color='orange')
        plt.xlabel('Training Steps')
        plt.ylabel('Accuracy')
        plt.title('Evaluation Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(plot_path, f"accuracy_plot_{name}_{date.today().strftime('%d-%m-%y')}_.png"))  # Save the plot as an image
        #plt.show()





# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_reliability_diagram(predictions, labels, save_path, n_bins=10):
    """Reliability diagram for calibration analysis"""
    ece, bin_data = compute_ece(predictions, labels, n_bins=n_bins)
    mce = compute_mce(predictions, labels, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(8, 8))

    if bin_data:
        confidences = [b['confidence'] for b in bin_data]
        accuracies = [b['accuracy'] for b in bin_data]
        sizes = [b['size'] for b in bin_data]

        ax.scatter(confidences, accuracies, s=[s * 2 for s in sizes],
                   alpha=0.6, c='blue', edgecolors='black')
        ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Calibration')
        ax.plot(confidences, accuracies, 'b-', alpha=0.3, linewidth=2)

    ax.set_xlabel('Predicted Confidence', fontsize=14)
    ax.set_ylabel('Actual Accuracy', fontsize=14)
    ax.set_title(f'Reliability Diagram\nECE = {ece:.4f}, MCE = {mce:.4f}', fontsize=16)
    ax.legend(fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return ece, mce


def plot_confusion_matrix(labels, predictions, class_names, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(labels, predictions)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(labels, pred_probs, save_path):
    """Plot ROC curve for binary classification"""
    fpr, tpr, thresholds = roc_curve(labels, pred_probs[:, 1])
    auc = roc_auc_score(labels, pred_probs[:, 1])

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curve', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    return auc


def plot_precision_recall_curve(labels, pred_probs, save_path):
    """Plot precision-recall curve"""
    precision, recall, thresholds = precision_recall_curve(labels, pred_probs[:, 1])

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_uncertainty_analysis(predictions, labels, uncertainties, save_path):
    """
    Comprehensive uncertainty analysis:
    1. Uncertainty distribution (correct vs incorrect)
    2. Uncertainty vs error rate
    3. Rejection curve
    """
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    if torch.is_tensor(uncertainties):
        uncertainties = uncertainties.cpu().numpy()

    predicted_labels = np.argmax(predictions, axis=1)
    errors = (predicted_labels != labels).astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. Uncertainty distribution
    ax = axes[0]
    correct_unc = uncertainties[errors == 0]
    incorrect_unc = uncertainties[errors == 1]

    ax.hist(correct_unc, bins=30, alpha=0.6, label=f'Correct (n={len(correct_unc)})',
            color='green', edgecolor='black')
    ax.hist(incorrect_unc, bins=30, alpha=0.6, label=f'Incorrect (n={len(incorrect_unc)})',
            color='red', edgecolor='black')
    ax.set_xlabel('Uncertainty', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Uncertainty Distribution', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # 2. Uncertainty vs Error Rate
    ax = axes[1]
    n_bins = 10
    unc_bins = np.linspace(uncertainties.min(), uncertainties.max(), n_bins + 1)
    bin_indices = np.digitize(uncertainties, unc_bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)

    bin_means = []
    error_rates = []
    bin_sizes = []

    for b in range(n_bins):
        mask = (bin_indices == b)
        if mask.sum() > 0:
            bin_means.append(uncertainties[mask].mean())
            error_rates.append(errors[mask].mean())
            bin_sizes.append(mask.sum())

    ax.plot(bin_means, error_rates, 'o-', linewidth=2, markersize=10, color='navy')
    for i, (x, y, size) in enumerate(zip(bin_means, error_rates, bin_sizes)):
        ax.text(x, y, f'n={size}', fontsize=8, ha='center', va='bottom')
    ax.set_xlabel('Mean Uncertainty (Binned)', fontsize=12)
    ax.set_ylabel('Error Rate', fontsize=12)
    ax.set_title('Uncertainty vs Error Rate', fontsize=14)
    ax.grid(alpha=0.3)

    # 3. Rejection curve
    ax = axes[2]
    sorted_indices = np.argsort(uncertainties)[::-1]
    sorted_errors = errors[sorted_indices]

    rejection_fractions = np.linspace(0, 1, 100)
    remaining_error_rates = []

    for frac in rejection_fractions:
        n_reject = int(frac * len(sorted_errors))
        if n_reject < len(sorted_errors):
            remaining_errors = sorted_errors[n_reject:]
            error_rate = remaining_errors.mean() if len(remaining_errors) > 0 else 0
        else:
            error_rate = 0
        remaining_error_rates.append(error_rate)

    ax.plot(rejection_fractions * 100, np.array(remaining_error_rates) * 100,
            linewidth=2, color='purple')
    ax.axhline(errors.mean() * 100, color='red', linestyle='--',
               linewidth=2, label=f'Baseline Error: {errors.mean() * 100:.2f}%')
    ax.set_xlabel('% Samples Rejected (High Uncertainty)', fontsize=12)
    ax.set_ylabel('Error Rate (%)', fontsize=12)
    ax.set_title('Rejection Curve', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    # Compute correlation
    correlation = np.corrcoef(uncertainties, errors)[0, 1]

    return correlation


def plot_confidence_histogram(predictions, labels, save_path):
    """Plot confidence histograms for correct and incorrect predictions"""
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()

    confidences = np.max(predictions, axis=1)
    predicted_labels = np.argmax(predictions, axis=1)
    correct = (predicted_labels == labels)

    correct_conf = confidences[correct]
    incorrect_conf = confidences[~correct]

    plt.figure(figsize=(10, 6))
    plt.hist(correct_conf, bins=30, alpha=0.6, label=f'Correct (n={len(correct_conf)})',
             color='green', edgecolor='black')
    plt.hist(incorrect_conf, bins=30, alpha=0.6, label=f'Incorrect (n={len(incorrect_conf)})',
             color='red', edgecolor='black')
    plt.xlabel('Prediction Confidence', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Prediction Confidence Distribution', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_per_class_uncertainty(predictions, labels, uncertainties, class_names, save_path):
    """Plot uncertainty distribution per class"""
    if torch.is_tensor(predictions):
        predictions = predictions.cpu().numpy()
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    if torch.is_tensor(uncertainties):
        uncertainties = uncertainties.cpu().numpy()

    fig, axes = plt.subplots(1, len(class_names), figsize=(6 * len(class_names), 5))
    if len(class_names) == 1:
        axes = [axes]

    for i, (ax, class_name) in enumerate(zip(axes, class_names)):
        mask = (labels == i)
        class_unc = uncertainties[mask]
        predicted_labels = np.argmax(predictions, axis=1)
        correct_mask = mask & (predicted_labels == labels)
        incorrect_mask = mask & (predicted_labels != labels)

        correct_unc = uncertainties[correct_mask]
        incorrect_unc = uncertainties[incorrect_mask]

        ax.hist(correct_unc, bins=20, alpha=0.6, label=f'Correct (n={len(correct_unc)})',
                color='green', edgecolor='black')
        ax.hist(incorrect_unc, bins=20, alpha=0.6, label=f'Incorrect (n={len(incorrect_unc)})',
                color='red', edgecolor='black')
        ax.set_xlabel('Uncertainty', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(f'{class_name} Class', fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_training_curves(history, save_path):
    """Plot and save training curves"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history['train_loss']) + 1)

    # Loss
    axes[0].plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    axes[0].plot(epochs, history['val_loss'], 'r-', label='Val', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training & Validation Loss', fontsize=14)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
    axes[1].plot(epochs, history['val_acc'], 'r-', label='Val', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training & Validation Accuracy', fontsize=14)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Training curves saved to {save_path}")


def plot_epistemic_vs_aleatoric(epistemic_unc, aleatoric_unc, errors, save_path):
    """
    Plot epistemic vs aleatoric uncertainty (for evidential models).

    Shows how the two types of uncertainty relate to prediction errors.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter plot
    ax = axes[0]
    correct_mask = (errors == 0)

    ax.scatter(epistemic_unc[correct_mask], aleatoric_unc[correct_mask],
               alpha=0.5, s=20, c='green', label='Correct', edgecolors='none')
    ax.scatter(epistemic_unc[~correct_mask], aleatoric_unc[~correct_mask],
               alpha=0.7, s=40, c='red', label='Incorrect', edgecolors='black', linewidths=0.5)

    ax.set_xlabel('Epistemic Uncertainty (Model)', fontsize=12)
    ax.set_ylabel('Aleatoric Uncertainty (Data)', fontsize=12)
    ax.set_title('Epistemic vs Aleatoric Uncertainty', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(alpha=0.3)

    # Density plot
    ax = axes[1]
    ax.hist2d(epistemic_unc.numpy(), aleatoric_unc.numpy(),
              bins=30, cmap='Blues', alpha=0.8)
    ax.set_xlabel('Epistemic Uncertainty', fontsize=12)
    ax.set_ylabel('Aleatoric Uncertainty', fontsize=12)
    ax.set_title('Uncertainty Density', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
