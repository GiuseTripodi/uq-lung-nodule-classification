#!/bin/bash --login
#SBATCH --job-name=uq_aggregate
#SBATCH --output=logs/slurm/aggregate_%j.out
#SBATCH --error=logs/slurm/aggregate_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --partition=serial
# -----------------------------------------------------------------------------
# Aggregate per-model evaluation results into a single master CSV.
#
# Prerequisites: all eval jobs from 02_eval_test.sh must have completed.
#
# Usage:
#   sbatch bash_commands/03_aggregate_plot.sh
# -----------------------------------------------------------------------------
# Repository root (override with: PROJECT_DIR=/path/to/repo sbatch ...)
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

echo "=========================================="
echo "Job ID   : ${SLURM_JOB_ID}"
echo "Started  : $(date)"
echo "=========================================="

mkdir -p logs/slurm

# Activate your Python environment here, e.g.:
#   source .venv/bin/activate

cd "${PROJECT_DIR}" || exit 1

echo "--- Aggregating results ---"
python -m src.aggregate_results \
    --results_dirs \
        "${PROJECT_DIR}/train_results_nodulemnist" \
        "${PROJECT_DIR}/train_results_lidc" \
    --output "${PROJECT_DIR}/results/master_results.csv"

echo "[Aggregate] Finished : $(date)"
