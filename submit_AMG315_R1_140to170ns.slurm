#!/bin/bash
#SBATCH --job-name=AMG315_R1_170ns
#SBATCH --account=def-vasilisa
#SBATCH --gres=gpu:h100_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/AMG315_R1_170ns_%j.out
#SBATCH --error=slurm_logs/AMG315_R1_170ns_%j.err

set -euo pipefail
cd ~/cannabinoid_receptor_modeling

module --force purge
module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 python/3.11 openmm/8.5.2

python scripts/run_CB1_checkpoint_continuation.py \
  --pdb systems/AMG315_CB1/replicas/R1/AMG315_CB1_prod_110to140ns_R1_final.pdb \
  --system systems/AMG315_CB1/AMG315_CB1_POPC_system.xml \
  --checkpoint systems/AMG315_CB1/replicas/R1/AMG315_CB1_prod_110to140ns_R1.chk \
  --prefix systems/AMG315_CB1/replicas/R1/AMG315_CB1_prod_140to170ns_R1 \
  --steps 15000000 \
  --expected-start-step 70000000
