#!/bin/bash --login
#SBATCH --job-name=uq_train
#SBATCH --output=logs/slurm/train_%j.out
#SBATCH --error=logs/slurm/train_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpuL
# -----------------------------------------------------------------------------
# Train a single model with a single dataset/mode combination.
# All hyperparameters are read from configs/experiments/<MODEL>.yaml.
#
# Usage — pass args directly:
#   sbatch 01_train.sh --model DenseNet121_BNN --dataset nodulemnist --mode evidential
#
# Or edit DEFAULT_ARGS below and submit with no arguments:
#   sbatch 01_train.sh
# -----------------------------------------------------------------------------
# Repository root (override with: PROJECT_DIR=/path/to/repo sbatch ...)
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

# =============================================================================
# Print job info
# =============================================================================
echo "=========================================="
echo "Job ID     : ${SLURM_JOB_ID}"
echo "Started    : $(date)"
echo "Job is using $NGPUS GPU(s) with ID(s) $CUDA_VISIBLE_DEVICES and $NSLOTS CPU core(s)"
echo "=========================================="

mkdir -p logs/slurm

# Activate your Python environment here, e.g.:
#   module load cuda && source .venv/bin/activate

# Default args used when the script is submitted with no arguments
if [ "$#" -eq 0 ]; then
  DEFAULT_ARGS=(
    --model    DenseNet121_BNN
    --dataset  nodulemnist
    --mode     evidential
    --save_dir "${PROJECT_DIR}/saves/train_models_nodulemnist"
  )
  set -- "${DEFAULT_ARGS[@]}"
fi

export CUDA_LAUNCH_BLOCKING=1

cd "${PROJECT_DIR}" || exit 1
python -m src.train "$@"

echo "[Train] Finished : $(date)"
