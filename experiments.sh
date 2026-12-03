#!/bin/bash
# Every experiment in the proposal, resumable: rerun the same command after an interruption and finished work is
# skipped, unfinished PPO runs resume from their last checkpoint.
#
#     bash experiments.sh local      # run everything on this machine, then analyze.py and plots.py
#     bash experiments.sh cluster    # print sbatch lines for the PPO runs (run "prep" and "baselines" first)
#     bash experiments.sh prep|baselines|retrain|train|report|check    # one stage locally
#     bash experiments.sh smoke      # every stage with tiny settings in a temporary directory: the end-to-end check
#
# Settings (environment variables): JOBS PPO runs at once (2), WORKERS env processes per run (CPUs / JOBS; about
# 110 MB each), SEEDS per method (5), STEPS env steps per run (2000000), EVAL_EPISODES in-training eval episodes
# (240), HELD_OUT held-out episodes (500), HARD the ablation instance (delay2). Outputs: runs/, results/, logs/,
# figures/, under the current directory.

set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-"uv run --project $HERE python"}
JOBS=${JOBS:-2}
CPUS=$(getconf _NPROCESSORS_ONLN)
WORKERS=${WORKERS:-$(( CPUS / JOBS > 1 ? CPUS / JOBS : 1 ))}
SEEDS=${SEEDS:-5}
STEPS=${STEPS:-2000000}
EVAL_EPISODES=${EVAL_EPISODES:-240}
HELD_OUT=${HELD_OUT:-500}
HARD=${HARD:-delay2}
BC=runs/bc.pt
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1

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
flags_of() { for i in "${INSTANCES[@]}"; do [ "${i%%:*}" = "$1" ] && { echo "${i#*:}"; return; }; done; exit 1; }
# eval every 20 iterations: at 240 episodes, evaluation then adds about 30% to the training steps
COMMON="--total-timesteps $STEPS --eval-episodes $EVAL_EPISODES --eval-freq 20"
LOCAL="--num-workers $WORKERS"  # the cluster gives each run its own CPUs

prep() {
  mkdir -p runs results logs
  [ -f runs/demos.npz ] || $PY "$HERE/demos.py" --out runs/demos.npz
  [ -f $BC ] || $PY "$HERE/bc.py" --demos runs/demos.npz --out $BC
}

baselines() {  # BC alone (p0) and the scripted controller on every instance
  for i in "${INSTANCES[@]}"; do
    name=${i%%:*} flags=${i#*:}
    [ -f "results/bc_$name.json" ] || $PY "$HERE/evaluate.py" --bc $BC $flags --num-episodes "$HELD_OUT" --out "results/bc_$name.json"
    [ -f "results/scripted_$name.json" ] || $PY "$HERE/evaluate.py" --scripted $flags --num-episodes "$HELD_OUT" --out "results/scripted_$name.json"
  done
}

retrain() {  # method (v): 100 scripted demos under the shift, BC on them, held-out evaluation under the shift
  for i in "${INSTANCES[@]}"; do
    name=${i%%:*} flags=${i#*:}
    [ "$name" = nominal ] && continue
    [ -f "results/retrain_$name.json" ] && continue
    $PY "$HERE/demos.py" $flags --out "runs/demos_$name.npz"
    $PY "$HERE/bc.py" --demos "runs/demos_$name.npz" --out "runs/bc_$name.pt"
    $PY "$HERE/evaluate.py" --bc "runs/bc_$name.pt" $flags --num-episodes "$HELD_OUT" --out "results/retrain_$name.json"
  done
}

joblist() {  # one line per PPO run: name seed flags
  for s in $(seq 1 "$SEEDS"); do
    for i in "${INSTANCES[@]}"; do
      name=${i%%:*} flags=${i#*:}
      echo "res_$name $s --bc $BC $flags"
      echo "scratch_$name $s --init-logstd 0 --learn-std $flags"
    done
    # alpha 0.1 with warm-up is the main run res_$HARD
    echo "abl_alpha0.3_$HARD $s --bc $BC --residual-scale 0.3 $(flags_of "$HARD")"
    echo "abl_alpha1.0_$HARD $s --bc $BC --residual-scale 1.0 $(flags_of "$HARD")"
    echo "abl_nowarmup_$HARD $s --bc $BC --actor-warmup 0 $(flags_of "$HARD")"
  done
}

one() {  # train and evaluate one run, resuming if it has a checkpoint
  local name=$1 seed=$2
  shift 2
  local run=${name}_s$seed
  [ -f "results/$run.json" ] && return
  local resume=""
  [ -f "runs/$run/last_ckpt.pt" ] && resume="--checkpoint runs/$run/last_ckpt.pt"
  echo "$(date +%H:%M) start $run"
  if $PY "$HERE/ppo.py" --seed "$seed" --exp-name "$run" $COMMON $LOCAL "$@" $resume >> "logs/$run.log" 2>&1 &&
     $PY "$HERE/evaluate.py" --checkpoint "runs/$run/last_ckpt.pt" --num-episodes "$HELD_OUT" $LOCAL --out "results/$run.json" >> "logs/$run.log" 2>&1; then
    echo "$(date +%H:%M) done  $run: $(grep success_at_end "logs/$run.log" | tail -1)"
  else
    echo "$(date +%H:%M) FAILED $run, see logs/$run.log"
  fi
}

train() {
  mkdir -p logs
  echo "$(joblist | wc -l | tr -d ' ') PPO runs, $JOBS at a time with $WORKERS env processes each"
  # strip trailing blanks: xargs -L joins a line that ends in one with the next (nominal has no flags)
  joblist | sed 's/[[:space:]]*$//' | xargs -P "$JOBS" -L 1 bash "$HERE/experiments.sh" one
}

report() {
  $PY "$HERE/analyze.py" --threshold "${THRESHOLD:-0.8}" --out results/summary.csv
  $PY "$HERE/plots.py" --out figures
}

lock() {  # a second copy in the same directory would double the processes and memory
  mkdir .experiments.lock 2> /dev/null || { echo "experiments.sh is already running here (else remove .experiments.lock)"; exit 1; }
  trap 'rmdir .experiments.lock' EXIT
}

case "${1:-}" in
  local) lock; prep; baselines; retrain; train; report ;;
  train) lock; train ;;
  smoke)  # a few minutes and about 1 GB; touches nothing in the current directory
    dir=${SMOKE_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/push_smoke.XXXXXX")}
    echo "smoke test in $dir"
    cd "$dir"
    export SEEDS=1 STEPS=4000 EVAL_EPISODES=20 HELD_OUT=20 JOBS=1 WORKERS=${WORKERS:-4} THRESHOLD=0.01
    bash "$HERE/experiments.sh" local && bash "$HERE/experiments.sh" check && echo "smoke test passed; outputs in $dir" ;;
  check)  # every expected output exists
    missing=0
    for f in runs/demos.npz $BC figures/curves.png results/summary.csv; do [ -f "$f" ] || { echo "missing $f"; missing=1; }; done
    for i in "${INSTANCES[@]}"; do
      name=${i%%:*}
      for f in "results/bc_$name.json" "results/scripted_$name.json"; do [ -f "$f" ] || { echo "missing $f"; missing=1; }; done
      [ "$name" = nominal ] || [ -f "results/retrain_$name.json" ] || { echo "missing results/retrain_$name.json"; missing=1; }
    done
    while read -r name seed _; do
      [ -f "results/${name}_s$seed.json" ] || { echo "missing results/${name}_s$seed.json"; missing=1; }
    done < <(joblist)
    [ $missing = 0 ] && echo "all outputs present" || exit 1 ;;
  prep|baselines|retrain|report) "$1" ;;
  one) shift; one "$@" ;;
  cluster)
    # one array job per (name, flags); seeds are the array index
    joblist | awk '$2 == 1' | while read -r name seed flags; do
      echo "NAME=$name FLAGS=\"$COMMON $flags\" sbatch --array=1-$SEEDS cluster/train.sbatch"
    done ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
