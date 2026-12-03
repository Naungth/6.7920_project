# Residual RL for pushing under dynamics shift

6.7920 final project: PPO learns a residual on a frozen behavior cloning (BC) policy in FetchPush, `a = clip(a_BC + alpha * u)`.

## Setup

```bash
uv sync
uv run pytest
```

MuJoCo is pinned below 3.12 because `gymnasium-robotics` 1.4.2 crashes on newer versions.

## Run

```bash
uv run python demos.py --out runs/demos.npz                                 # 100 scripted demos
uv run python bc.py --demos runs/demos.npz --out runs/bc.pt                 # base policy
uv run python ppo.py --bc runs/bc.pt --exp-name res_s1                      # residual on BC
uv run python ppo.py --init-logstd 0 --learn-std --exp-name scratch_s1      # PPO from scratch
uv run python evaluate.py --checkpoint runs/res_s1/last_ckpt.pt --out results/res_s1.json
uv run python evaluate.py --bc runs/bc.pt                                   # BC alone
uv run python evaluate.py --scripted                                        # scripted controller
uv run tensorboard --logdir runs
```

Every script takes the shifts `--friction`, `--mass`, `--delay` and `--block-noise`. Examples:

```bash
uv run python ppo.py --bc runs/bc.pt --friction 0.3 --exp-name res_friction0.3_s1
uv run python evaluate.py --bc runs/bc.pt --friction 1 0.5 0.3 --delay 0 1 --out results/bc_grid.json  # every combination
uv run python demos.py --friction 0.3 --out runs/demos_friction0.3.npz      # method (v): BC on shifted demos
uv run python analyze.py --out results/summary.csv --plot results/p0_vs_speed.png
```

On Engaging, use `cluster/train.sbatch` (one array task per seed). `bash cluster/sweep.sh` prints the full grid of instances, methods and ablations (`SUBMIT=1` submits it), and `bash cluster/sweep.sh baselines` prints the BC and scripted evaluations that `analyze.py` needs for p0.

Without SLURM, `bash cluster/sweep.sh | uv run python cluster/run_local.py --jobs 8` runs the same jobs on one machine. [`colab/sweep.ipynb`](https://colab.research.google.com/github/Naungth/6.7920_project/blob/colab/colab/sweep.ipynb) does this on Colab and saves to Google Drive.

## Files

- `envs.py`: FetchPush with flat observations and the dynamics shifts
- `demos.py`: scripted controller and demo collection
- `bc.py`: behavior cloning
- `residual.py`: BC policy, residual wrapper, actor-critic
- `ppo.py`: training
- `evaluate.py`: held-out evaluation, same episodes for every policy
- `analyze.py`: steps to 80% success, held-out results and BC success p0 per run group

## Development notes

**Episodes and reward**
- Every episode is exactly 50 steps with no early termination. One rollout is one whole episode per env, so there is no done handling or auto-reset; adding termination means changing `compute_gae` and the rollout.
- The value after step 50 is 0 (finite horizon). The observation has no time index, so the critic cannot see how many steps are left. Adding one is untested.
- PPO trains on `reward + 1`, then divides by a running std. `train/return` logs the original reward.

**Policies**
- The BC checkpoint is `BCPolicy().state_dict()`, with `obs_mean` and `obs_std` filled from the demos by `bc.py`.
- Demos are nominal dynamics, successful episodes only. The scripted controller is stateless.
- BC sees raw observations. The residual sees its own running-normalized, clipped observation plus the base action.
- From scratch is the same code with a zero base and `residual_scale` forced to 1.

**Shifts**
- All shifts and their nominal values are in `envs.NOMINAL`. A new shift needs a `PushEnv` argument, an entry in `NOMINAL`, and a field of the same name in the `Args` of `ppo.py`, `evaluate.py` and `demos.py`.
- `block_noise` is Gaussian on block position only, redrawn every step. Rotation and velocities stay clean. The proposal does not specify this, so change it if we want a per-episode bias.
- `friction` scales the sliding friction of the table and block geoms. MuJoCo uses the larger of the two geoms' frictions, so the block-table contact changes by exactly this factor while finger-block contact (friction 1) does not.
- `mass` scales the block mass and inertia.
- `delay` executes each action that many steps later, and zeros until then.
- Scripted controller success over 60 held-out episodes: nominal 1.00, friction 0.3 0.45, friction 0.1 0.22, block noise 0.01 m 0.43, delay 1 0.85, delay 2 0.38, and mass 2.5× and 3× both 1.00. Mass barely matters because the gripper is position-controlled and Coulomb sliding deceleration does not depend on mass. Expect the heavy block instance to be close to nominal.
- BC success p0 (100 demos, 500 held-out episodes): nominal 0.452, friction 0.5 0.436, friction 0.3 0.474, mass 2 0.446, mass 3 0.460, delay 1 0.296, delay 2 0.148, block noise 0.01 0.158, block noise 0.02 0.066. Friction and mass do not hurt BC, so `HARD` in `cluster/sweep.sh` should not stay at friction 0.3; the notebook uses delay 2.
- Checkpoints from before a shift existed load as nominal for that shift.

**Analysis**
- `ppo.py` appends every in-training evaluation to `runs/<run>/eval.jsonl` and writes `args.json`. `analyze.py` takes steps to threshold from these, so they come from the noisy 120-episode evaluation. Seeds that never reach the threshold count as infinitely slow in the median.
- `jerk` is the mean norm of the second difference of the commanded xyz action (before any delay), in action units.
- p0 comes from `evaluate.py --bc` outputs in `results/`, matched by BC path and shift.
- `demos.npz` stores `env_steps`, the interaction cost of collecting the demos, for comparing method (v) with the RL budget.

**Evaluation**
- Use `success_at_end`. About 6% of episodes start with the block already at the goal, which inflates `success_once`.
- Seeds from 1,000,000 are for in-training evaluation and from 2,000,000 for held-out evaluation. Demos start at 0; keep them below 1,000,000.
- In-training evaluation uses only 120 episodes and picks `best_ckpt.pt`, so it is noisy and optimistic. Report `evaluate.py` numbers.

**Status**
- Nominal held-out `success_at_end` (500 episodes, one BC seed each): scripted 0.982, BC with 30 demos 0.248, 100 demos 0.452, 300 demos 0.502. We use 100 demos (the proposal said about 30), since BC with 30 is weak even without a shift.
- Hyperparameters are untuned. One seed, 400k steps, `--residual-scale 0.3`, on an earlier BC policy from 30 other demos (not `runs/bc.pt`), nominal dynamics: held-out `success_at_end` went from 0.324 [0.284, 0.366] to 0.384 [0.342, 0.427] over 500 episodes. The intervals overlap, so treat it as a smoke test.
- From scratch with the same budget stayed at about 0.07, the already-solved rate.
- `cluster/train.sbatch` and `cluster/sweep.sh` have only been run locally, not on Engaging. Check the partition name first.

## To do

- Run the sweep, then choose the hardest instance for the ablations (`HARD` in `cluster/sweep.sh`)
- Method (v) runs: shifted demos, `bc.py`, `evaluate.py --bc` on that instance

## Credits

Adapted from our 6.4210 team project, [6.4210-final](https://github.com/zhizhen-kyle-luo/6.4210-final), which builds on the [ManiSkill](https://github.com/haosulab/ManiSkill) PPO baseline (from [CleanRL](https://github.com/vwxyzjn/cleanrl)) and [ResiP](https://github.com/ankile/robust-rearrangement).
