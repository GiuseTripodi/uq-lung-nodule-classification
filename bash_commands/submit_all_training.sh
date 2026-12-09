#!/bin/bash
# Submit one training job per model-mode combination for a given dataset.
#
# BNN models support all 5 modes:
#   baseline, mc_dropout, evidential, static_weights, calibration_aware
#
# Standard (non-BNN) models — ResNet18_3D, ResNet50_3D — have no dropout and
# no F.relu evidence output, so they are restricted to the 2 modes that do not
# require stochastic inference or Dirichlet outputs:
#   baseline, static_weights
#
# DenseNet121_3D has dropout and F.relu for evidential, so it uses all 5 modes.
#
# Usage:
#   bash ./submit_all_training.sh nodulemnist
#   bash ./submit_all_training.sh lidc
# ---------------------------------------------------------------------------
DATASET=${1:?Usage: $0 <dataset>  (nodulemnist | lidc)}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Models that support all 5 training modes
BNN_MODELS=(
    DenseNet121_3D
    DenseNet121_BNN
    DenseNet169_BNN
    EfficientNet3D_BNN
    ResNet18_BNN_3D
    ResNet50_BNN_3D
    ViT3D_BNN
    SwinViT3D_BNN
)

# Standard models: no dropout → only deterministic modes
STANDARD_MODELS=(
    ResNet18_3D
    ResNet50_3D
)

ALL_MODES=(
    baseline
    mc_dropout
    evidential
    static_weights
    calibration_aware
)

STANDARD_MODES=(
    baseline
    static_weights
)

N_BNN=$((${#BNN_MODELS[@]} * ${#ALL_MODES[@]}))
N_STD=$((${#STANDARD_MODELS[@]} * ${#STANDARD_MODES[@]}))
echo "Submitting $N_BNN BNN jobs + $N_STD standard jobs = $((N_BNN + N_STD)) total for dataset=${DATASET}"
echo "-------------------------------------------------------------------"

for MODEL in "${BNN_MODELS[@]}"; do
    for MODE in "${ALL_MODES[@]}"; do
        JOB_ID=$(sbatch --parsable "${SCRIPT_DIR}/01_train.sh" \
            --model   "$MODEL"   \
            --dataset "$DATASET" \
            --mode    "$MODE")
        echo "  $JOB_ID  $MODEL / $MODE"
    done
done

for MODEL in "${STANDARD_MODELS[@]}"; do
    for MODE in "${STANDARD_MODES[@]}"; do
        JOB_ID=$(sbatch --parsable "${SCRIPT_DIR}/01_train.sh" \
            --model   "$MODEL"   \
            --dataset "$DATASET" \
            --mode    "$MODE")
        echo "  $JOB_ID  $MODEL / $MODE"
    done
done

echo "-------------------------------------------------------------------"
echo "All jobs submitted. Monitor with: squeue -u \$USER"
