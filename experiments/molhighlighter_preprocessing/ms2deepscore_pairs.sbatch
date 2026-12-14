#!/bin/bash
# Pick 5 MassSpecGym train-fold references per GeMS rand50k query from the saved
# MS2DeepScore embeddings, balanced across similarity bins. Needs the outputs of
# ms2deepscore_embed.sbatch. Arguments after the script name go to
# pair_ms2deepscore.py (e.g. --bin-edges, --max-fdr, --overwrite).
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/ms2deepscore_pairs.sbatch
#SBATCH --job-name=ms2deepscore_pairs
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

REPO=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments
SCRIPT_DIR=${REPO}/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ms2deepscore

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
umask 007

echo "Started on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
python -u "${SCRIPT_DIR}/pair_ms2deepscore.py" \
  --out-dir "${REPO}/data/molhighlighter_preprocessing/pairs_rand50k" "$@"
echo "Finished $(date)"
