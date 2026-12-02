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
uv run python demos.py --out runs/demos.npz                                 # 30 scripted demos
uv run python bc.py --demos runs/demos.npz --out runs/bc.pt                 # base policy
uv run python ppo.py --bc runs/bc.pt --exp-name res_s1                      # residual on BC
uv run python ppo.py --init-logstd 0 --learn-std --exp-name scratch_s1      # PPO from scratch
uv run python evaluate.py --checkpoint runs/res_s1/last_ckpt.pt --out results/res_s1.json
uv run python evaluate.py --bc runs/bc.pt                                   # BC alone
uv run python evaluate.py --scripted                                        # scripted controller
uv run tensorboard --logdir runs
```

On Engaging, use `cluster/train.sbatch` (one array task per seed).

## Files

- `envs.py`: FetchPush with flat observations and optional block position noise
- `demos.py`: scripted controller and demo collection
- `bc.py`: behavior cloning
- `residual.py`: BC policy, residual wrapper, actor-critic
- `ppo.py`: training
- `evaluate.py`: held-out evaluation, same episodes for every policy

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
- `block_noise` is Gaussian on block position only, redrawn every step. Rotation and velocities stay clean. The proposal does not specify this, so change it if we want a per-episode bias.
- A new shift needs a `PushEnv` option, an `Args` field in `ppo.py`, an entry in its resume check, and support in `evaluate.py`, which only knows `block_noise`.

**Evaluation**
- Use `success_at_end`. About 6% of episodes start with the block already at the goal, which inflates `success_once`.
- Seeds from 1,000,000 are for in-training evaluation and from 2,000,000 for held-out evaluation. Demos start at 0; keep them below 1,000,000.
- In-training evaluation uses only 120 episodes and picks `best_ckpt.pt`, so it is noisy and optimistic. Report `evaluate.py` numbers.

**Status**
- Nominal held-out `success_at_end` (500 episodes, one BC seed each): scripted 0.982, BC with 30 demos 0.248, 100 demos 0.452, 300 demos 0.502. BC is weak even without a shift, so decide on the number of demos before running the comparison.
- Hyperparameters are untuned. One seed, 400k steps, `--residual-scale 0.3`, on an earlier BC policy from 30 other demos (not `runs/bc.pt`), nominal dynamics: held-out `success_at_end` went from 0.324 [0.284, 0.366] to 0.384 [0.342, 0.427] over 500 episodes. The intervals overlap, so treat it as a smoke test.
- From scratch with the same budget stayed at about 0.07, the already-solved rate.
- `cluster/train.sbatch` has only been run locally, not on Engaging. Check the partition name first.

## To do

- Low friction, heavy block and action delay in `envs.py`
- Action jerk metric

## Credits

Adapted from our 6.4210 team project, [6.4210-final](https://github.com/zhizhen-kyle-luo/6.4210-final), which builds on the [ManiSkill](https://github.com/haosulab/ManiSkill) PPO baseline (from [CleanRL](https://github.com/vwxyzjn/cleanrl)) and [ResiP](https://github.com/ankile/robust-rearrangement).
