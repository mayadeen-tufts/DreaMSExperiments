#!/bin/bash
# Label peak subformulas for all of MassSpecGym (231,104 spectra) with MIST's
# labeler (MolHighlighter's unchanged copy), using MassSpecGym's own formulas and
# adducts. Output: one JSON per spectrum in data/massspecgym/subformulae/, the
# flat layout MolHighlighter's loader reads.
#
# parent_mass is set to precursor_mz for the labeler. The labeler drops peaks above
# parent_mass + 1, and this setting reproduces the labels MolHighlighter was trained
# on (297 of 300 sampled spectra identical; the official neutral parent_mass
# matched only 154). The downloaded MassSpecGym.tsv is not modified.
#
# Submit from anywhere:
#   sbatch experiments/molhighlighter_preprocessing/massspecgym_labels.sbatch
#SBATCH --job-name=massspecgym_labels
#SBATCH -p batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/molhighlighter_preprocessing/logs/%x_%j.out

set -euo pipefail

DATA=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments/data/massspecgym
LABELER_DIR=/cluster/tufts/hassounlab/mdeen01/MolHighlighter-MSGym-retrain/flare/subformula_assign
INPUT="${DATA}/labeler_input.tsv"
OUT="${DATA}/subformulae"

if [ -e "${OUT}" ] && [ "$(ls "${OUT}" | wc -l)" -ge 231104 ]; then
  echo "${OUT} already has all spectra; nothing to do."
  exit 0
fi

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate molhighlighter

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "Started on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, $(date)"
umask 007

python -B - "${DATA}/MassSpecGym.tsv" "${INPUT}" <<'PY'
import sys
import pandas as pd
df = pd.read_csv(sys.argv[1], sep="\t")
df = df[["identifier", "mzs", "intensities", "precursor_mz", "formula", "adduct"]]
df = df.rename(columns={"precursor_mz": "parent_mass"})
df.to_csv(sys.argv[2], sep="\t", index=False)
print(f"Wrote {len(df)} spectra to {sys.argv[2]}", flush=True)
PY

cd "${LABELER_DIR}"
python -B -u assign_subformulae.py --spec-files "${INPUT}" --labels-file "${INPUT}" \
  --output-dir "${OUT}" --mass-diff-thresh 20 --num-workers "${SLURM_CPUS_PER_TASK}"

N=$(ls "${OUT}" | wc -l)
echo "Label files: ${N} of 231104"
rm -f "${INPUT}"
echo "Finished $(date)"
