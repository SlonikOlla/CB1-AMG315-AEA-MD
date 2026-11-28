#!/bin/bash
#SBATCH --job-name=CB1_Clust170
#SBATCH --account=def-vasilisa
#SBATCH --array=1-2
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/CB1_Clust170_%A_%a.out
#SBATCH --error=slurm_logs/CB1_Clust170_%A_%a.err

set -euo pipefail

cd "$HOME/cannabinoid_receptor_modeling"

export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

LIGANDS=(AEA AMG315)

I=$((SLURM_ARRAY_TASK_ID - 1))

envs/mdtraj_analysis/bin/python -u \
    scripts/analyze_CB1_170ns_expanded_clustering.py \
    "${LIGANDS[$I]}"
