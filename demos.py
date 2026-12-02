"""Collect scripted pushing demonstrations under nominal dynamics.

uv run python demos.py --out runs/demos.npz
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from envs import ACT_DIM, HORIZON, PushEnv


@dataclass
class Args:
    out: str = "runs/demos.npz"
    num_demos: int = 100
    seed: int = 0
    """first episode seed; stay below 1_000_000, where the evaluation seeds start"""


def scripted_action(obs):
    """Go above a point behind the block, descend, then push toward the goal. Stateless, for one observation."""
    gripper, block, goal = obs[:3], obs[3:6], obs[25:28]
    action = np.zeros(ACT_DIM, np.float32)
    to_goal = goal[:2] - block[:2]
    dist = np.linalg.norm(to_goal)
    if dist < 0.015:
        return action
    push_dir = to_goal / dist

    behind = block[:2] - 0.07 * push_dir
    offset = gripper[:2] - block[:2]
    along = offset @ push_dir
    sideways = np.linalg.norm(offset - along * push_dir)
    if along < -0.03 and sideways < 0.015 and gripper[2] < block[2] + 0.03:  # lined up: push
        target, gain = np.append(block[:2] + (min(dist, 0.05) - 0.02) * push_dir, block[2]), 8
    elif np.linalg.norm(gripper[:2] - behind) > 0.015:  # travel above the block
        target, gain = np.append(behind, block[2] + 0.07), 15
    else:  # descend
        target, gain = np.append(behind, block[2]), 15
    action[:3] = np.clip(gain * (target - gripper), -1, 1)
    return action


def collect(num_demos, seed):
    """Successful episodes only: obs (num_demos, HORIZON, 28), actions (num_demos, HORIZON, 4), and attempts made"""
    env, demos, attempts = PushEnv(), [], 0
    while len(demos) < num_demos:
        obs, _ = env.reset(seed=seed + attempts)
        attempts += 1
        episode = []
        for _ in range(HORIZON):
            action = scripted_action(obs)
            episode.append((obs, action))
            obs, reward, *_ = env.step(action)
        if reward == 0:
            demos.append(episode)
    env.close()
    obs, actions = (np.array([[step[i] for step in d] for d in demos]) for i in range(2))
    return obs, actions, attempts


if __name__ == "__main__":
    args = tyro.cli(Args)
    obs, actions, attempts = collect(args.num_demos, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, obs=obs, actions=actions)
    print(f"saved {len(obs)} demos from {attempts} attempts to {args.out}")
