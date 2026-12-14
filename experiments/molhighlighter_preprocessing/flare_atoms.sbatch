#!/bin/bash
# Encode every reference molecule in the teacher predictions into per-atom
# 512-dim embeddings with MolHighlighter's fine-tuned FLARE_GCN (CPU is enough).
# Arguments after the script name go to encode_flare_atoms.py (e.g. --overwrite).
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/flare_atoms.sbatch
#SBATCH --job-name=flare_atoms
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

SCRIPT_DIR=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate molhighlighter

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
umask 007

echo "Started on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
python -u -W ignore "${SCRIPT_DIR}/encode_flare_atoms.py" --weights finetuned --device cpu "$@"
echo "Finished $(date)"
