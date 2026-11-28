#!/bin/bash
#SBATCH -J mischmasch_ssm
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
RUN=ssm_5esm                        # -> $OUT/models/$RUN/{best.pt,test_data/,inference/}

# 1) train on the 5 default ESMs (CanESM5, ACCESS-ESM1-5, MPI-ESM1-2-LR, MIROC6,
#    IPSL-CM6A-LR) and all default training scenarios. ssp126 is held out of
#    training and used as test data (ssp245 is in training instead). After
#    training this also writes the emuvaluate-style test arrays.
python $REPO/run_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --test-scenarios ssp126 \
    --members-per-gmt 1 \
    --num-workers 4
# test data: ONE emulation per ESM member of ssp126 (all members, each driven
# by that member's own GMT) -> as many emulated runs as the ESM has members

# 2) all emulations the notebook plots (notebooks/ssm_inference.ipynb only reads these)
python $REPO/infer_ssm.py \
    --out-root $OUT \
    --run-name $RUN \
    --scenario ssp126 \
    --n-members 10 \
    --start-years none,50,100
