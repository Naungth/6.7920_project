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
uv run python ppo.py --bc runs/bc.pt --exp-name res_s1                      # residual on BC
uv run python ppo.py --init-logstd 0 --learn-std --exp-name scratch_s1      # PPO from scratch
uv run python evaluate.py --checkpoint runs/res_s1/last_ckpt.pt --out results/res_s1.json
uv run python evaluate.py --bc runs/bc.pt                                   # BC alone
uv run tensorboard --logdir runs
```

On Engaging, use `cluster/train.sbatch` (one array task per seed).

## Files

- `envs.py`: FetchPush with flat observations and optional block position noise
- `residual.py`: BC policy, residual wrapper, actor-critic
- `ppo.py`: training
- `evaluate.py`: held-out evaluation, same episodes for every policy

The main metric is `success_at_end`. About 6% of episodes start with the block already at the goal, which inflates `success_once`.

## To do

- Demonstrations and BC training; save `BCPolicy().state_dict()` from `residual.py`
- Low friction, heavy block and action delay in `envs.py`
- Scripted controller baseline and action jerk metric

## Credits

Adapted from our 6.4210 team project, [6.4210-final](https://github.com/zhizhen-kyle-luo/6.4210-final), which builds on the [ManiSkill](https://github.com/haosulab/ManiSkill) PPO baseline (from [CleanRL](https://github.com/vwxyzjn/cleanrl)) and [ResiP](https://github.com/ankile/robust-rearrangement).
