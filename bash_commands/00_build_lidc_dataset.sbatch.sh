#!/bin/bash --login
#SBATCH --job-name=lidc_dataset
#SBATCH --output=logs/slurm/lidc_dataset_%j.out
#SBATCH --error=logs/slurm/lidc_dataset_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --partition=serial
# -----------------------------------------------------------------------------
# One-time pipeline: extract nodule annotations from LIDC-IDRI → patient-level
# stratified split → cache 3D patches as .pt files.
#
# Prerequisites:
#   - pylidc configured with the DICOM path in ~/.pylidcrc
#
# Usage:
#   sbatch bash_commands/00_build_lidc_dataset.sbatch.sh
#
# Output:
#   saves/data/train_test_val_lidc/{train,val,test}_nodules.pkl
#   cache/{train,val,test}/sample_*.pt
# -----------------------------------------------------------------------------
# Repository root (override with: PROJECT_DIR=/path/to/repo sbatch ...)
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"

SAVE_PATH="${PROJECT_DIR}/saves/data/train_test_val_lidc"
CACHE_DIR="${PROJECT_DIR}/cache"
PATCH_SIZE=48
MIN_AGREEMENT=4

echo "=========================================="
echo "Job ID       : ${SLURM_JOB_ID}"
echo "Started      : $(date)"
echo "Project dir  : ${PROJECT_DIR}"
echo "Save path    : ${SAVE_PATH}"
echo "Cache dir    : ${CACHE_DIR}"
echo "Patch size   : ${PATCH_SIZE}"
echo "Min agreement: ${MIN_AGREEMENT}"
echo "=========================================="

mkdir -p logs/slurm

# Activate your Python environment here, e.g.:
#   module load cuda && source .venv/bin/activate

cd "${PROJECT_DIR}" || exit 1

python -m src.utils.create_training_nodule_lidc \
    --save_path   "${SAVE_PATH}"    \
    --cache_dir   "${CACHE_DIR}"    \
    --patch_size  "${PATCH_SIZE}"   \
    --min_agreement "${MIN_AGREEMENT}"

echo "[LIDC Dataset] Finished : $(date)"
