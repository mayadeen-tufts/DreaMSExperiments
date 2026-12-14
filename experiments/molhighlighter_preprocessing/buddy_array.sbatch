#!/bin/bash
# Run BUDDY on GeMS_A1_DreaMS_rand50k in 25 batches of 2,000 spectra (rows 0-49,999).
# Each array task runs one batch; finished batches are skipped, so resubmitting
# only reruns the batches that are missing.
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/buddy_array.sbatch
# Check progress:
#   conda activate buddy
#   python experiments/molhighlighter_preprocessing/buddy_io.py data/molhighlighter_preprocessing/buddy_rand50k
#
# --array=0-24 must match 50,000 spectra / BATCH_SIZE. "%5" = at most 5 batches at once.
#SBATCH --job-name=buddy_rand50k
#SBATCH -p batch
#SBATCH --array=0-24%5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%A_%a.out

set -euo pipefail

BATCH_SIZE=2000
SCRIPT_DIR=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/experiments/molhighlighter_preprocessing

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate buddy

export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Task ${SLURM_ARRAY_TASK_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, started $(date)"
python -u "${SCRIPT_DIR}/run_buddy_batch.py" \
  --batch-index "${SLURM_ARRAY_TASK_ID}" \
  --batch-size "${BATCH_SIZE}" \
  --n-cpu "${SLURM_CPUS_PER_TASK}"
echo "Finished $(date)"
