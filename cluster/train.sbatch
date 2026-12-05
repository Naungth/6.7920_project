#!/bin/bash
# One run per seed, then its held-out evaluation. Resubmitting resumes unfinished runs. Submit from the experiment
# folder (outputs go under it) with CODE set to the project; NAME=<experiment> bash experiments.sh cluster prints
# the lines, e.g.
#     cd experiments/<experiment> && CODE=~/project NAME=res_nominal FLAGS="--bc runs/bc.pt" sbatch --array=1-5 ~/project/cluster/train.sbatch
# Tested locally only, not on Engaging; check the partition name.
#SBATCH --job-name=push
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
export OMP_NUM_THREADS=1
CODE=${CODE:-.}
mkdir -p logs
RUN=${NAME:?set NAME}_s$SLURM_ARRAY_TASK_ID
CKPT=runs/$RUN/last_ckpt.pt
[ -f "$CKPT" ] && RESUME="--checkpoint $CKPT" || RESUME=""
uv run --project "$CODE" python "$CODE/ppo.py" --seed "$SLURM_ARRAY_TASK_ID" --exp-name "$RUN" --num-workers "$SLURM_CPUS_PER_TASK" ${FLAGS:-} $RESUME
uv run --project "$CODE" python "$CODE/evaluate.py" --checkpoint "runs/$RUN/last_ckpt.pt" --num-workers "$SLURM_CPUS_PER_TASK" --out "results/$RUN.json"
