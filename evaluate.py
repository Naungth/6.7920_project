"""Score a policy on held-out episodes; every policy sees the same starts and goals.

uv run python evaluate.py --checkpoint runs/<run>/last_ckpt.pt --out results/<run>.json
uv run python evaluate.py --bc runs/bc.pt    # base policy alone
uv run python evaluate.py --scripted        # scripted controller
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import tyro

from demos import scripted_action
from envs import ACT_DIM, HORIZON, make_envs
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
    """noise levels to sweep; defaults to the training noise"""
    num_episodes: int = 500
    num_envs: int = 10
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
    out = dict(success_at_end=[], success_once=[], residual_norm=[])
    for start in range(0, num_episodes, envs.num_envs):
        obs, _ = envs.reset(seed=[seed + start + i for i in range(envs.num_envs)])
        success, norms = [], []
        for _ in range(HORIZON):
            u = policy(obs)
            obs, reward, *_ = envs.step(u)
            success.append(reward == 0)
            norms.append((envs.scale * u).norm(dim=-1))
        success = torch.stack(success)
        # success_at_end is the main metric: about 6% of episodes start solved, which inflates success_once
        out["success_at_end"].append(success[-1].float())
        out["success_once"].append(success.any(0).float())
        out["residual_norm"].append(torch.stack(norms).mean(0))
    return {k: torch.cat(v)[:num_episodes] for k, v in out.items()}


def main(args):
    if sum([args.checkpoint is not None, args.bc is not None, args.scripted]) != 1:
        raise SystemExit("pass exactly one of --checkpoint, --bc and --scripted")
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = ckpt["args"]
        agent = ResidualAgent()
        agent.load_state_dict(ckpt["agent"])
        policy, base, scale, noise = agent.get_mean, load_base(cfg["bc"]), cfg["residual_scale"], cfg["block_noise"]
    else:
        base = scripted_base if args.scripted else load_base(args.bc)
        policy, scale, noise = lambda obs: torch.zeros(len(obs), ACT_DIM), 0.0, 0.0

    results = []
    for level in args.block_noise or (noise,):
        envs = ResidualWrapper(make_envs(args.num_envs, level), base, scale)
        episodes = run_episodes(envs, policy, args.num_episodes, args.seed)
        envs.close()
        row = {k: v.mean().item() for k, v in episodes.items()}
        lo, hi = wilson(int(episodes["success_at_end"].sum()), args.num_episodes)
        print(f"noise {level:g} m: success_at_end {row['success_at_end']:.3f} [{lo:.3f}, {hi:.3f}]  "
              f"success_once {row['success_once']:.3f}  residual_norm {row['residual_norm']:.3f}")
        results.append(dict(block_noise=level, **row, ci95=(lo, hi), episodes={k: v.tolist() for k, v in episodes.items()}))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(args=vars(args), results=results), indent=1))


if __name__ == "__main__":
    main(tyro.cli(Args))
