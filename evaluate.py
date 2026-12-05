"""Score a policy on held-out episodes; every policy sees the same starts and goals.

uv run python evaluate.py --checkpoint runs/<run>/last_ckpt.pt --out results/<run>.json
uv run python evaluate.py --bc runs/bc.pt    # base policy alone
uv run python evaluate.py --scripted        # scripted controller
uv run python evaluate.py --bc runs/bc.pt --friction 1 0.5 0.3 --delay 0 1    # every combination of these shifts
"""

import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro

from demos import scripted_action
from envs import ACT_DIM, HORIZON, NOMINAL, describe, make_envs, shift_of
from residual import ResidualAgent, ResidualWrapper, load_base


@dataclass
class Args:
    checkpoint: Optional[str] = None
    """ppo.py checkpoint"""
    bc: Optional[str] = None
    """BC checkpoint, evaluated without a residual"""
    scripted: bool = False
    """evaluate the scripted controller from demos.py"""
    block_noise: Optional[tuple[float, ...]] = None
    """values to sweep for each shift; an unset shift stays at the checkpoint's training value, or nominal"""
    friction: Optional[tuple[float, ...]] = None
    mass: Optional[tuple[float, ...]] = None
    delay: Optional[tuple[int, ...]] = None
    num_episodes: int = 500
    num_envs: int = 10
    num_workers: int = 4
    """env processes, about 100 MB each plus 10 MB per env; more is faster. Does not change results"""
    seed: int = 2_000_000
    """first episode seed; kept apart from ppo.py's in-training eval seeds"""
    out: Optional[str] = None


def scripted_base(obs):
    return torch.as_tensor(np.stack([scripted_action(o) for o in obs.numpy()]))


def wilson(k, n, z=1.96):
    """95% confidence interval for k successes in n episodes"""
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


@torch.no_grad()
def run_episodes(envs, policy, num_episodes, seed):
    """Per-episode metrics; episode i always uses seed + i."""
    out = dict(success_at_end=[], success_once=[], residual_norm=[], jerk=[])
    for start in range(0, num_episodes, envs.num_envs):
        obs, _ = envs.reset(seed=[seed + start + i for i in range(envs.num_envs)])
        success, norms, actions = [], [], []
        for _ in range(HORIZON):
            u = policy(obs)
            obs, _, _, _, info = envs.step(u)
            success.append(torch.as_tensor(info["is_success"]) > 0)  # the same with sparse and dense rewards
            norms.append((envs.scale * u).norm(dim=-1))
            actions.append(envs.action[:, :3])  # commanded, before any delay; the gripper dimension does nothing
        success = torch.stack(success)
        # success_at_end is the main metric: about 6% of episodes start solved, which inflates success_once
        out["success_at_end"].append(success[-1].float())
        out["success_once"].append(success.any(0).float())
        out["residual_norm"].append(torch.stack(norms).mean(0))
        # jerk: mean norm of the second difference of the commanded displacement, in action units per step^2
        actions = torch.stack(actions)
        out["jerk"].append((actions[2:] - 2 * actions[1:-1] + actions[:-2]).norm(dim=-1).mean(0))
    return {k: torch.cat(v)[:num_episodes] for k, v in out.items()}


def load_policy(checkpoint=None, bc=None, scripted=False):
    """(policy, wrap, trained): policy maps wrapped observations to u, wrap(envs) is the ResidualWrapper that
    executes it, and trained is the shift the policy was trained under. Pass exactly one argument."""
    if sum([checkpoint is not None, bc is not None, scripted]) != 1:
        raise SystemExit("pass exactly one of --checkpoint, --bc and --scripted")
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg = ckpt["args"]
        features = dict(time_feature=cfg.get("time_feature", False), goal_feature=cfg.get("goal_feature", False),
                        task_frame=cfg.get("task_frame", False))
        agent = ResidualAgent(tanh_mean=cfg.get("tanh_mean", False), **features)
        agent.load_state_dict(ckpt["agent"])
        policy, base, scale, trained = agent.get_mean, load_base(cfg["bc"]), cfg["residual_scale"], shift_of(cfg)
    else:
        features = {}
        base = scripted_base if scripted else load_base(bc)
        policy, scale, trained = lambda obs: torch.zeros(len(obs), ACT_DIM), 0.0, dict(NOMINAL)
    return policy, lambda envs: ResidualWrapper(envs, base, scale, **features), trained


def main(args):
    policy, wrap, trained = load_policy(args.checkpoint, args.bc, args.scripted)
    grid = {k: getattr(args, k) or (trained[k],) for k in NOMINAL}
    results = []
    for values in itertools.product(*grid.values()):
        shift = dict(zip(grid, values))
        envs = wrap(make_envs(args.num_envs, num_workers=args.num_workers, **shift))
        episodes = run_episodes(envs, policy, args.num_episodes, args.seed)
        envs.close()
        row = {k: v.mean().item() for k, v in episodes.items()}
        lo, hi = wilson(int(episodes["success_at_end"].sum()), args.num_episodes)
        print(f"{describe(shift)}: success_at_end {row['success_at_end']:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"success_once {row['success_once']:.3f}  residual_norm {row['residual_norm']:.3f}  jerk {row['jerk']:.3f}")
        results.append(dict(**shift, **row, ci95=(lo, hi), episodes={k: v.tolist() for k, v in episodes.items()}))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(args=vars(args), results=results), indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
