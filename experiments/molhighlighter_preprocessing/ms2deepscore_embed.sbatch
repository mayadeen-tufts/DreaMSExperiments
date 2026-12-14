#!/bin/bash
# Compute and save MS2DeepScore embeddings for the GeMS rand50k queries and for all of
# MassSpecGym (every fold; the pairing step picks the reference folds). Each output
# that already exists is skipped.
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/ms2deepscore_embed.sbatch
#SBATCH --job-name=ms2deepscore_embed
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

SCRIPT_DIR=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ms2deepscore

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
umask 007

echo "Started on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
python -u -W ignore "${SCRIPT_DIR}/embed_ms2deepscore.py" --source gems
python -u -W ignore "${SCRIPT_DIR}/embed_ms2deepscore.py" --source massspecgym
echo "Finished $(date)"
