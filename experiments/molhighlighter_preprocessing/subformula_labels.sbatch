#!/bin/bash
# Label peak subformulas, with MIST's labeler, for every BUDDY batch that has
# finished and isn't labeled yet. Safe to submit while the BUDDY array is still
# running: it labels what is done so far, and a later run picks up the rest.
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/subformula_labels.sbatch
#SBATCH --job-name=subformulae_rand50k
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

SCRIPT_DIR=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate molhighlighter

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Started on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
python -u "${SCRIPT_DIR}/run_subformula_labels.py" --num-workers "${SLURM_CPUS_PER_TASK}"
echo "Finished $(date)"
