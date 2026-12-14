#!/bin/bash
# Run MolHighlighter on (GeMS query, MassSpecGym reference) pairs on one GPU.
# Arguments after the script name go straight to run_molhighlighter_inference.py.
#
# GPU smoke test on the 8 test pairs (labels for their references are in the test folder):
#   T=data/molhighlighter_preprocessing/inference_test
#   sbatch experiments/molhighlighter_preprocessing/molhighlighter_inference.sbatch \
#     --pairs $T/pairs.tsv --out-dir $T/out_gpu --msg-labels-dir $T/msg_labels
#
# Real run, once data/massspecgym/subformulae is complete:
#   sbatch experiments/molhighlighter_preprocessing/molhighlighter_inference.sbatch \
#     --pairs PAIRS.tsv --out-dir OUT_DIR
#
# A100 is requested because the env's PyTorch 1.13 / CUDA 11.7 build predates the
# newer GPU types on this cluster (H100, H200, L40S, RTX Pro 6000).
#SBATCH --job-name=molhighlighter_infer
#SBATCH -p gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

REPO=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments
cd "${REPO}"

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate molhighlighter

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Started on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u -c "import torch; print('torch', torch.__version__, 'cuda available', torch.cuda.is_available())"
python -u experiments/molhighlighter_preprocessing/run_molhighlighter_inference.py --device cuda "$@"
echo "Finished $(date)"
