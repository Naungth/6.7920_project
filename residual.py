import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

from envs import ACT_DIM, OBS_DIM


class RunningNorm(nn.Module):
    """Running mean/std; buffers, so they are saved with the agent."""

    def __init__(self, shape=(), clip=5.0, min_std=1e-2):
        super().__init__()
        self.clip, self.min_std = clip, min_std
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        x = x.reshape(-1, *self.mean.shape)
        n, delta, total = len(x), x.mean(0) - self.mean, self.count + len(x)
        self.var.copy_((self.var * self.count + x.var(0, unbiased=False) * n + delta**2 * self.count * n / total) / total)
        self.mean += delta * n / total
        self.count.copy_(total)

    def forward(self, x, center=True):
        x = x - self.mean if center else x
        return (x / self.var.sqrt().clamp(min=self.min_std)).clamp(-self.clip, self.clip)


class BCPolicy(nn.Module):
    """Base policy. BC training fills obs_mean/obs_std and saves state_dict()."""

    def __init__(self, hidden=256):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(OBS_DIM))
        self.register_buffer("obs_std", torch.ones(OBS_DIM))
        self.net = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, ACT_DIM))

    def forward(self, obs):
        return self.net((obs - self.obs_mean) / self.obs_std).clamp(-1, 1)


def load_base(path):
    """Frozen BC policy, or a zero base (PPO from scratch) when path is None."""
    if path is None:
        return lambda obs: torch.zeros(len(obs), ACT_DIM)
    base = BCPolicy()
    base.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return base.eval().requires_grad_(False)


class ResidualWrapper(gym.vector.VectorWrapper):
    """Executes clip(base + scale * u). Observations are torch tensors with the base action appended."""

    def __init__(self, envs, base, scale):
        super().__init__(envs)
        self.base, self.scale = base, scale
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM + ACT_DIM,), np.float32)

    @torch.no_grad()
    def augment(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        self.base_action = self.base(obs)
        return torch.cat([obs, self.base_action], -1)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.augment(obs), info

    def step(self, u):
        self.action = (self.base_action + self.scale * u).clamp(-1, 1)
        obs, reward, terminated, truncated, info = self.env.step(self.action.numpy())
        return self.augment(obs), torch.as_tensor(reward, dtype=torch.float32), terminated, truncated, info


class ResidualAgent(nn.Module):
    """Actor-critic whose actor head starts at zero, so training starts at the base policy."""

    def __init__(self, init_logstd=-1.0, learn_std=False):
        super().__init__()
        self.obs_norm = RunningNorm((OBS_DIM,))
        self.reward_norm = RunningNorm()
        self.actor_mean = self.mlp(ACT_DIM, head_std=0.0)
        self.critic = self.mlp(1, head_std=0.25)
        self.actor_logstd = nn.Parameter(torch.full((1, ACT_DIM), init_logstd), requires_grad=learn_std)

    @staticmethod
    def mlp(out_dim, head_std, hidden=256):
        layers = []
        for d in (OBS_DIM + ACT_DIM, hidden):
            linear = nn.Linear(d, hidden)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.ReLU()]
        head = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(head.weight, head_std)
        nn.init.zeros_(head.bias)
        return nn.Sequential(*layers, head)

    def normalize(self, x):
        # the base action is already in [-1, 1]
        return torch.cat([self.obs_norm(x[..., :OBS_DIM]), x[..., OBS_DIM:]], -1)

    def get_mean(self, x):
        return self.actor_mean(self.normalize(x))

    def get_action_and_value(self, x, action=None):
        x = self.normalize(x)
        mean = self.actor_mean(x)
        dist = Normal(mean, self.actor_logstd.exp().expand_as(mean))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)
