#!/bin/bash
#SBATCH -J mischmasch_ssm_5esm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -o logs/ssm5_%j.o
#SBATCH -e logs/ssm5_%j.e
#SBATCH --export=ALL

set -euo pipefail

module purge
module load Python/3.11.5-GCCcore-13.2.0
source /hdrive/all_users/schwind/venvs/scales-dl/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

REPO=/home/schwind/MischMasch
OUT=/hdrive/all_users/schwind/MischMasch
RUN=ssm_5esm_gauss

# 5 ESMs with a DISTRIBUTIONAL ESM embedding: the context encoder outputs a
# mean and variance (latent neural process / beta-VAE), 8-dimensional, with a
# hierarchical prior (learned per-ESM centres ~ N(0, I), learned within-ESM
# scale), the neural-process consistency term, and no ESM-identity loss.
# Everything else = v2 defaults (path features, forced head, ...).
# To test an unseen ESM, add e.g.:  --holdout-models IPSL-CM6A-LR
python $REPO/run_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --esm-mode context \
    --esm-latent gaussian \
    --esm-prior hierarchical \
    --d-esm 8 \
    --esm-kl-weight 0.001 \
    --esm-np-kl-weight 0.001 \
    --esm-id-loss-weight 0 \
    --test-scenarios ssp126 \
    --members-per-gmt 1 \
    --num-workers 4

# notebook data, plus 10 NEW ESMs sampled from the prior per test run
python $REPO/infer_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --scenario ssp126 \
    --n-members 10 \
    --start-years none,50,100 \
    --rnn-teacher-forcing \
    --prior-samples 10
