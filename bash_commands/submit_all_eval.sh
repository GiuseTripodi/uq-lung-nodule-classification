#!/bin/bash
# Submit one eval job per dataset (2 jobs total).
# Each job evaluates all trained models in saves/train_models_{dataset}/ on the
# test set and writes results to train_results_{dataset}/.
#
# Usage:
#   bash ./submit_all_eval.sh
# ---------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASETS=(nodulemnist lidc)

echo "Submitting ${#DATASETS[@]} eval jobs (one per dataset)"
echo "-------------------------------------------------------------------"

for DATASET in "${DATASETS[@]}"; do
    JOB_ID=$(sbatch --parsable "${SCRIPT_DIR}/02_eval_test.sh" "${DATASET}")
    echo "  ${JOB_ID}  ${DATASET}"
done

echo "-------------------------------------------------------------------"
echo "All eval jobs submitted. Monitor with: squeue -u \$USER"
