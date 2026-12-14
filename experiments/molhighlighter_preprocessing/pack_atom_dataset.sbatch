#!/bin/bash
# Pack the rand50k pairs, teacher probabilities and FLARE atom embeddings into the
# atom-pair HDF5 for DreaMS training. Arguments after the script name go to
# pack_atom_dataset.py (e.g. --atom-emb-dtype float16, --overwrite).
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/pack_atom_dataset.sbatch
#SBATCH --job-name=pack_atom_dataset
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

SCRIPT_DIR=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate ms2deepscore

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
umask 007

echo "Started on $(hostname), $(date)"
python -u -W ignore "${SCRIPT_DIR}/pack_atom_dataset.py" "$@"
echo "Finished $(date)"
