# Uncertainty-Driven Training for 3D Calibrated Lung Nodule Classification

[![Paper](https://img.shields.io/badge/Paper-ICANN%202026-blue)](https://link.springer.com/chapter/10.1007/978-3-032-38407-2_21)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--38407--2__21-informational)](https://doi.org/10.1007/978-3-032-38407-2_21)

Official code for the paper **"Uncertainty-Driven Training for Three-Dimensional Calibrated Lung Nodule Classification"**
(G. Tripodi, A. De Rosis, S. Rezaeiravesh — The University of Manchester),
published in *Artificial Neural Networks and Machine Learning – ICANN 2026*, Lecture Notes in Computer Science, Springer, pp. 260–271.

📄 **Paper:** <https://doi.org/10.1007/978-3-032-38407-2_21>

Deep 3D classifiers for CT lung nodules are often accurate but **overconfident**. This repository
implements a training framework in which **per-class uncertainty, estimated on a held-out validation
set, is fed back into the loss** to reweight classes that are both under-performing and uncertain —
improving probability calibration without sacrificing accuracy.

<p align="center">
  <img src="assets/overview.png" alt="Overview of the uncertainty-driven training framework" width="100%">
</p>
<p align="center">
  <em>Overview of the framework (Fig. 1 of the paper). Epistemic/aleatoric uncertainty estimated on the
  validation set (via MC Dropout or Evidential Deep Learning) drives class reweighting in the loss;
  post-hoc temperature scaling yields calibrated test-time probabilities.</em>
</p>

## Highlights

- **Uncertainty-driven class reweighting** with two UQ estimators:
  - **Monte Carlo Dropout (MCD)** — epistemic uncertainty from K stochastic forward passes
  - **Evidential Deep Learning (EDL)** — Dirichlet evidence head, single-pass epistemic + aleatoric uncertainty
- **Validation-based weights** (never computed on training samples) to avoid circular dependence on the
  optimisation objective; weights are activated after a warm-up and updated periodically:

  $$\bar w_c = \frac{\bar u_c + \mu}{a_c + \lambda}, \qquad w_c = \mathrm{clip}\!\left(\frac{\bar w_c}{\max_k \bar w_k}\,\gamma,\; w_{\min},\; w_{\max}\right)$$

  where $a_c$ is the validation accuracy and $\bar u_c$ the mean validation uncertainty of class $c$.
- **7 backbones across 5 families**, all in 3D: ResNet-18/50, DenseNet-121/169, EfficientNet, ViT, Swin Transformer.
- **4 training strategies** compared: focal-loss baseline, MCD-guided, EDL-guided, calibration-aware (differentiable soft-ECE).
- **Post-hoc temperature scaling** fitted on validation logits.
- **Full UQ evaluation**: ECE, MCE, Brier score, AUROC for error detection, risk–coverage / AURC,
  bootstrap 95% confidence intervals.
- **Fully config-driven**: every hyperparameter lives in `configs/experiments/<Model>.yaml`.

## Key results

On **LIDC-IDRI** (809 nodules, patient-level split), after temperature scaling:

| Backbone | Method | AUC | Acc | ECE ↓ | Brier ↓ |
|---|---|---|---|---|---|
| ResNet-18 | Focal loss | 0.95 | 0.87 | 0.09 | 0.22 |
| ResNet-18 | **MCD-guided** | **0.95** | **0.89** | **0.04** | **0.19** |
| DenseNet-169 | Focal loss | 0.94 | 0.86 | 0.06 | 0.21 |
| DenseNet-169 | **EDL-guided** | 0.90 | **0.90** | **0.03** | **0.18** |

- Uncertainty-driven training keeps discrimination on par with conventional training while reducing
  ECE by **up to ~65%** on LIDC-IDRI.
- Gains are most consistent on **convolutional** backbones; transformer backbones benefit less, and EDL
  can collapse on ViT at low input resolution.
- **Temperature scaling** is highly effective across all configurations (typically 25–60% relative ECE reduction).
- **EDL** adds only modest training overhead and is ~70–80% faster at inference than MCD.

<p align="center">
  <img src="assets/results.png" alt="Accuracy vs AUROC-ED and risk-coverage curves" width="100%">
</p>
<p align="center">
  <em>(Fig. 2 of the paper) Left: post-calibration accuracy vs. uncertainty quality (AUROC-ED) per training mode,
  averaged over architectures. Right: risk–coverage curves for selective prediction (mean ± 1 std across architectures).</em>
</p>

Results generalise to **NoduleMNIST3D** (MedMNIST v2). See the [paper](https://doi.org/10.1007/978-3-032-38407-2_21) for complete tables.

## Repository structure

```
configs/experiments/      Per-model YAML configs (model, data, loss, per-dataset/per-mode overrides)
src/
  models/                 3D backbones; *_BNN variants add dropout before the head (MCD) / evidence output (EDL)
  losses/                 FocalLoss, EvidentialLoss, CalibrationAwareLoss (soft-ECE)
  trainer/                SimpleTrainer, EfficientUncertaintyTrainer (MCD), EvidentialUncertaintyTrainer (EDL)
  data_loader/            LIDC-IDRI patch dataset + cache, NoduleMNIST3D
  utils/                  LIDC preprocessing, UQ metrics, transforms, plotting
  train.py                YAML-driven training entry point
  eval.py                 Test evaluation: temperature scaling, metrics, bootstrap CIs, plots
  aggregate_results.py    Collects all runs into a single results CSV
bash_commands/            SLURM job scripts for the full pipeline
```

## Installation

```bash
git clone https://github.com/<your-username>/uq-lung-nodule-classification.git
cd uq-lung-nodule-classification
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# for LIDC-IDRI preprocessing only:
pip install pylidc
```

## Data

| Key | Dataset | Setup |
|---|---|---|
| `nodulemnist` | NoduleMNIST3D (MedMNIST v2) | Downloaded automatically |
| `lidc` | LIDC-IDRI | Download from [TCIA](https://www.cancerimagingarchive.net/collection/lidc-idri/), configure `~/.pylidcrc`, then build the cache (below) |

LIDC-IDRI protocol: slice thickness ≤ 3 mm, nodules annotated by all four radiologists with diameter ≥ 3 mm;
mean malignancy < 2.5 → benign, > 3.5 → malignant, ambiguous cases excluded; 48³ voxel patches.

```bash
python -m src.utils.create_training_nodule_lidc --save_path ./saves/data/train_test_val_lidc --cache_dir ./cache
```

No data or trained weights are distributed with this repository.

## Usage

**Train** a model (`--mode`: `baseline`, `mc_dropout`, `evidential`, `calibration_aware`, `static_weights`):

```bash
python -m src.train --model ResNet18_BNN_3D --dataset lidc --mode mc_dropout
python -m src.train --model DenseNet169_BNN --dataset nodulemnist --mode evidential
```

Checkpoints are written to `saves/train_models_{dataset}/`.

**Evaluate** every trained checkpoint for a dataset (temperature scaling on validation, metrics on test):

```bash
python -m src.eval --dataset lidc --models_dir ./saves/train_models_lidc --output_dir ./train_results_lidc
```

**Aggregate** all runs into one CSV:

```bash
python -m src.aggregate_results --results_dirs train_results_lidc train_results_nodulemnist
```

On a SLURM cluster, `bash_commands/submit_all_training.sh <dataset>` launches the full grid of
models × modes, followed by `submit_all_eval.sh` and `03_aggregate.sh`.

**Smoke test** for all architectures:

```bash
python -m src.models.test_new_models
```

## Available models

| Model | Variant |
|---|---|
| `ResNet18_3D`, `ResNet50_3D`, `DenseNet121_3D` | Standard (deterministic) |
| `ResNet18_BNN_3D`, `ResNet50_BNN_3D` | MCD / EDL capable |
| `DenseNet121_BNN`, `DenseNet169_BNN` | MCD / EDL capable |
| `EfficientNet3D_BNN` | MCD / EDL capable |
| `ViT3D_BNN`, `SwinViT3D_BNN` | MCD / EDL capable |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{tripodi2026uncertainty,
  title     = {Uncertainty-Driven Training for Three-Dimensional Calibrated Lung Nodule Classification},
  author    = {Tripodi, Giuseppe and De Rosis, Alessandro and Rezaeiravesh, Saleh},
  booktitle = {Artificial Neural Networks and Machine Learning -- ICANN 2026},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer Nature Switzerland},
  pages     = {260--271},
  year      = {2026},
  doi       = {10.1007/978-3-032-38407-2_21},
  url       = {https://doi.org/10.1007/978-3-032-38407-2_21}
}
```
