#!/bin/bash
# Submit the proposal's experiments: every instance with the BC residual and PPO from scratch (5 seeds each),
# then the alpha and critic warm-up ablations on the hardest instance. Prints the commands unless SUBMIT=1.
#     bash cluster/sweep.sh                  # dry run
#     SUBMIT=1 bash cluster/sweep.sh
# Afterwards, on any machine with runs/ and results/:
#     bash cluster/sweep.sh baselines | bash # held-out BC and scripted success on every instance, for p0
#     uv run python analyze.py --out results/summary.csv --plot results/p0_vs_speed.png
# Untested on Engaging, like train.sbatch.

set -euo pipefail
BC=${BC:-runs/bc.pt}
SEEDS=${SEEDS:-1-5}
HARD=${HARD:-"--friction 0.3"}  # pick from the instances once their BC success is known

# name:flags; plain arrays, since macOS ships bash 3
INSTANCES=(
  "nominal:"
  "friction0.5:--friction 0.5"
  "friction0.3:--friction 0.3"
  "mass2:--mass 2"
  "mass3:--mass 3"
  "noise0.01:--block-noise 0.01"
  "noise0.02:--block-noise 0.02"
  "delay1:--delay 1"
  "delay2:--delay 2"
)

if [ "${1:-}" = baselines ]; then
  for inst in "${INSTANCES[@]}"; do
    name=${inst%%:*} flags=${inst#*:}
    echo "uv run python evaluate.py --bc $BC $flags --out results/bc_$name.json"
    echo "uv run python evaluate.py --scripted $flags --out results/scripted_$name.json"
  done
  exit
fi

submit() {  # name, flags
  local cmd="NAME=$1 FLAGS=\"$2\" sbatch --array=$SEEDS cluster/train.sbatch"
  if [ "${SUBMIT:-0}" = 1 ]; then NAME=$1 FLAGS=$2 sbatch --array="$SEEDS" cluster/train.sbatch; else echo "$cmd"; fi
}

[ "${SUBMIT:-0}" = 1 ] && mkdir -p logs
for inst in "${INSTANCES[@]}"; do
  name=${inst%%:*} flags=${inst#*:}
  submit "res_$name" "--bc $BC $flags"
  submit "scratch_$name" "--init-logstd 0 --learn-std $flags"
done
for alpha in 0.1 0.3 1.0; do
  submit "abl_alpha${alpha}" "--bc $BC --residual-scale $alpha $HARD"
done
submit "abl_nowarmup" "--bc $BC --actor-warmup 0 $HARD"
