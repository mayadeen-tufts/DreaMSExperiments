#!/bin/bash
#SBATCH --job-name DreaMS_atom_match_smoke
#SBATCH -p gpu
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 00:30:00
#SBATCH --output %x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maya.deen@tufts.edu

# DreaMS pre-training + atom-match distillation (dreams/models/dreams/atom_match.py).
# SSL flags are identical to pre_train.sh (baseline job 7605692). Settings via environment variables, e.g.
#   sbatch --export=ALL,JOB_KEY=smoke_lam1,ATOM_LOSS_W=1.0 atom_match_smoke.sh
# Chained continuation of the same run (resumes from <run_dir>/last.ckpt):
#   sbatch --dependency=afterany:<jobid> --export=ALL,JOB_KEY=atom_match_lam1,ATOM_LOSS_W=1.0 pre_train_atom_match.sh
# Start from the baseline weights instead of scratch: add PRE_TRAINED_PTH=<ckpt> (only on the first job of a run).

: "${JOB_KEY:?Set JOB_KEY (a new name; reusing a name resumes that run)}"
ATOM_LOSS_W="${ATOM_LOSS_W:-1.0}"
ATOM_BATCH_SIZE="${ATOM_BATCH_SIZE:-64}"

# Activate conda environment
module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate dreams

# Export project definitions
$(python -c "from dreams.definitions import export; export()")

# Move to running dir
export RUNS_ROOT=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments
mkdir -p "$RUNS_ROOT/dreams/runs"
cd "$RUNS_ROOT/dreams/runs" || exit 3
export WANDB_DIR="$RUNS_ROOT/dreams/runs"

ATOM_DATASET="$RUNS_ROOT/data/molhighlighter_preprocessing/atom_pairs_rand50k.h5"
PRE_TRAINED_ARGS=()
if [ -n "${PRE_TRAINED_PTH:-}" ]; then PRE_TRAINED_ARGS=(--pre_trained_pth "$PRE_TRAINED_PTH"); fi

srun python3 "${DREAMS_DIR}/training/train.py" \
 --project_name ATOM_MATCH_SMOKE \
 --job_key "${JOB_KEY}" \
 --run_name "${JOB_KEY}" \
 --no_wandb \
 --resume \
 --atom_match \
 --atom_dataset_pth "${ATOM_DATASET}" \
 --atom_loss_w "${ATOM_LOSS_W}" \
 --atom_loss_w_warmup_steps 5000 \
 --atom_batch_size "${ATOM_BATCH_SIZE}" \
 --atom_pool lse \
 "${PRE_TRAINED_ARGS[@]}" \
 --n_samples 100000 \
 --frac_masks 0.3 \
 --train_regime pre-training \
 --dataset_pth "${GEMS_DIR}/GeMS_A/GeMS_A10.hdf5" \
 --val_check_interval 0.1 \
 --train_objective mask_mz_hot \
 --hot_mz_bin_size 0.05 \
 --dformat A \
 --model DreaMS \
 --ff_peak_depth 1 \
 --ff_fourier_depth 5 \
 --ff_fourier_d 512 \
 --ff_out_depth 1 \
 --prec_intens 1.1 \
 --num_devices 1 \
 --max_epochs 3000 \
 --log_every_n_steps 20 \
 --seed 3402 \
 --n_layers 7 \
 --n_heads 8 \
 --d_peak 44 \
 --d_fourier 980 \
 --lr 1e-4 \
 --batch_size 256 \
 --dropout 0.1 \
 --save_top_k 2 \
 --att_dropout 0.1 \
 --residual_dropout 0.1 \
 --ff_dropout 0.1 \
 --weight_decay 0 \
 --attn_mech dot-product \
 --train_precision 32 \
 --mask_peaks \
 --mask_intens_strategy intens_p \
 --max_peaks_n 60 \
 --ssl_probing_depth 0 \
 --focal_loss_gamma 5 \
 --no_transformer_bias \
 --n_warmup_steps 5000 \
 --fourier_strategy lin_float_int \
 --mz_shift_aug_p 0.2 \
 --mz_shift_aug_max 50 \
 --pre_norm \
 --graphormer_mz_diffs \
 --ret_order_loss_w 0.2
