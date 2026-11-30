#!/bin/bash
#SBATCH -J mischmasch_ssm_access
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8          # dataloader workers (teacher-forcing + rollout loaders)
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -o logs/ssm_%j.o           # the logs/ directory must exist before sbatch
#SBATCH -e logs/ssm_%j.e
#SBATCH --export=ALL

set -euo pipefail                  # inference only runs if training succeeded

module purge
module load Python/3.11.5-GCCcore-13.2.0
source /hdrive/all_users/schwind/venvs/scales-dl/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
python --version
which python

REPO=/home/schwind/MischMasch
OUT=/hdrive/all_users/schwind/MischMasch
RUN=ssm_access                      # -> $OUT/models/$RUN/{best.pt,best_phase1.pt,test_data/,inference/}

# ACCESS-only diagnostic run with all v2 improvements (defaults in
# misch_masch/ssm/config.py): path features (GMT moving averages 10-300 yr,
# disequilibrium, 50-yr trend, depth below peak) over the whole record, forced-
# mean head + residual diffusion, shortened/noisy DiT prefixes, 250-year
# unrolls with truncated backprop every 50 years, overshoot scenarios
# up-weighted x2. One ESM -> no ESM conditioning needed (--esm-mode none).
# ssp126 is held out of training and used as test data.
python $REPO/run_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --models ACCESS-ESM1-5 \
    --esm-mode none \
    --test-scenarios ssp126 \
    --members-per-gmt 1 \
    --num-workers 4
# test data: ONE emulation per ACCESS ssp126 member, driven by its own GMT

# notebook data for the final model (phase 2), incl. the diagnostic in which
# the RNN reads the real years (drift vs. conditioning)
python $REPO/infer_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --scenario ssp126 \
    --n-members 10 \
    --start-years none,50,100 \
    --rnn-teacher-forcing

# same for the best phase-1 (teacher-forcing) checkpoint: does the rollout
# phase make the model more conservative?
python $REPO/infer_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --checkpoint $OUT/models/$RUN/best_phase1.pt \
    --out-dir $OUT/models/$RUN/inference_phase1 \
    --scenario ssp126 \
    --n-members 10 \
    --start-years none
