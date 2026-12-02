"""Train the base policy by behavior cloning.

uv run python bc.py --demos runs/demos.npz --out runs/bc.pt
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

from residual import BCPolicy


@dataclass
class Args:
    demos: str = "runs/demos.npz"
    out: str = "runs/bc.pt"
    seed: int = 0
    steps: int = 3000
    batch_size: int = 256
    learning_rate: float = 1e-3


def train_bc(obs, actions, args):
    """Policy and final loss from (num_demos, HORIZON, dim) arrays."""
    torch.manual_seed(args.seed)
    obs, actions = (torch.as_tensor(x, dtype=torch.float32).flatten(0, 1) for x in (obs, actions))
    policy = BCPolicy()
    policy.obs_mean.copy_(obs.mean(0))
    policy.obs_std.copy_(obs.std(0).clamp(min=1e-2))  # some dimensions are nearly constant
    nobs = (obs - policy.obs_mean) / policy.obs_std
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate)
    for _ in range(args.steps):
        mb = torch.randint(len(obs), (args.batch_size,))
        # policy.net, not policy: clipping the output would zero gradients outside [-1, 1]
        loss = ((policy.net(nobs[mb]) - actions[mb]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return policy, loss.item()


if __name__ == "__main__":
    args = tyro.cli(Args)
    with np.load(args.demos) as demos:
        policy, loss = train_bc(demos["obs"], demos["actions"], args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), args.out)
    print(f"final loss {loss:.5f}, saved to {args.out}")
