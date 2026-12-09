#!/bin/bash --login
#SBATCH --job-name=uq_eval
#SBATCH --output=logs/slurm/eval_%j.out
#SBATCH --error=logs/slurm/eval_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpuL
# -----------------------------------------------------------------------------
# Evaluate all trained models for a dataset on the test set.
# Loads every checkpoint from saves/train_models_{dataset}/, runs temperature
# calibration on val, evaluates on test, and writes per-model results to
# train_results_{dataset}/ and a combined evaluation_summary.csv.
#
# Usage:
#   sbatch bash_commands/02_eval_test.sh nodulemnist
#   sbatch bash_commands/02_eval_test.sh lidc
# -----------------------------------------------------------------------------
# Repository root (override with: PROJECT_DIR=/path/to/repo sbatch ...)
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

DATASET=${1:?Usage: $0 <dataset>  (nodulemnist | lidc)}

echo "=========================================="
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Dataset    : ${DATASET}"
echo "Started    : $(date)"
echo "=========================================="

mkdir -p logs/slurm

# Activate your Python environment here, e.g.:
#   module load cuda && source .venv/bin/activate

cd "${PROJECT_DIR}" || exit 1

python -m src.eval \
    --dataset    "${DATASET}" \
    --models_dir "${PROJECT_DIR}/saves/train_models_${DATASET}" \
    --output_dir "${PROJECT_DIR}/train_results_${DATASET}"

echo "[Eval] Finished : $(date)"
