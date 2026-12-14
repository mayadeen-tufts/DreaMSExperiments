#!/bin/bash
#SBATCH --job-name DreaMS_smoke
#SBATCH -p gpu
#SBATCH --nodes 1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task 8
#SBATCH --mem 64G
#SBATCH --time 00:30:00
#SBATCH --output %x_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=maya.deen@tufts.edu

module purge
source ~/miniforge3/etc/profile.d/conda.sh
conda activate dreams

export RUNS_ROOT=/cluster/tufts/hassounlab/mdeen01/DreaMSExperiments
$(python -c "from dreams.definitions import export; export()")

mkdir -p "$RUNS_ROOT/dreams/runs"
cd "$RUNS_ROOT/dreams/runs" || exit 3

python3 "${DREAMS_DIR}/training/train.py" \
 --project_name SMOKE \
 --job_key smoke_test \
 --run_name smoke_test \
 --no_wandb \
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