#!/bin/bash
#SBATCH --job-name=CB1_Pose170
#SBATCH --account=def-vasilisa
#SBATCH --array=1-6
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/CB1_Pose170_%A_%a.out
#SBATCH --error=slurm_logs/CB1_Pose170_%A_%a.err

set -euo pipefail

cd "$HOME/cannabinoid_receptor_modeling"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

LIGANDS=(AEA AEA AEA AMG315 AMG315 AMG315)
REPLICAS=(R1 R2 R3 R1 R2 R3)

I=$((SLURM_ARRAY_TASK_ID - 1))

envs/mdtraj_analysis/bin/python -u \
    scripts/extract_CB1_170ns_pose_features.py \
    "${LIGANDS[$I]}" "${REPLICAS[$I]}"
