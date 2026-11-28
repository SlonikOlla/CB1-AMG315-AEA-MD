#!/bin/bash
#SBATCH --job-name=CB1_Stab170
#SBATCH --account=def-vasilisa
#SBATCH --array=1-6
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/CB1_Stab170_%A_%a.out
#SBATCH --error=slurm_logs/CB1_Stab170_%A_%a.err

set -euo pipefail

cd "$HOME/cannabinoid_receptor_modeling"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

case "$SLURM_ARRAY_TASK_ID" in
    1) LIGAND=AEA;    REPLICA=R1 ;;
    2) LIGAND=AEA;    REPLICA=R2 ;;
    3) LIGAND=AEA;    REPLICA=R3 ;;
    4) LIGAND=AMG315; REPLICA=R1 ;;
    5) LIGAND=AMG315; REPLICA=R2 ;;
    6) LIGAND=AMG315; REPLICA=R3 ;;
esac

envs/mdtraj_analysis/bin/python -u \
    scripts/analyze_AMG315_AEA_80to170ns_stability.py \
    "$LIGAND" "$REPLICA"
