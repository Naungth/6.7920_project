import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.normal import Normal

from envs import ACT_DIM, HORIZON, OBS_DIM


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


def input_dim(time_feature=False, goal_feature=False, task_frame=False):
    """Size of the observations ResidualWrapper gives the agent."""
    return OBS_DIM + ACT_DIM + 3 * goal_feature + 8 * task_frame + time_feature


def push_frame(obs):
    """Unit vectors in the xy plane: forward from the block toward the goal, and left of that."""
    forward = obs[:, 25:27] - obs[:, 3:5]
    norm = forward.norm(dim=-1, keepdim=True)
    forward = torch.where(norm > 1e-6, forward / norm.clamp(min=1e-6), torch.tensor([1.0, 0.0]))
    return forward, torch.stack([-forward[:, 1], forward[:, 0]], -1)


def to_frame(v, forward, left):
    return torch.stack([(v * forward).sum(-1), (v * left).sum(-1)], -1)


class ResidualWrapper(gym.vector.VectorWrapper):
    """Executes clip(base + scale * u). Observations are torch tensors with the base action appended; then with
    goal_feature the block-to-goal vector (in decimetres), which the observation holds only as two absolute
    positions, as ManiSkill's PushCube observation does; then with time_feature the fraction of the episode left:
    with a finite horizon the return depends on it, and the critic cannot otherwise tell the start of an episode
    from its end.

    task_frame (from scratch only) makes every episode look alike whatever the direction of the push: it adds the
    gripper's offset from the block, the block-goal distance and the block and gripper velocities, in a frame
    whose x axis points from the block to the goal, and reads the first two components of u as x and y in that
    frame. ManiSkill's PushCube, which PPO solves, always pushes the same way."""

    def __init__(self, envs, base, scale, time_feature=False, goal_feature=False, task_frame=False):
        super().__init__(envs)
        self.base, self.scale, self.t = base, scale, 0
        self.time_feature, self.goal_feature, self.task_frame = time_feature, goal_feature, task_frame
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, (input_dim(time_feature, goal_feature, task_frame),), np.float32)

    @torch.no_grad()
    def augment(self, obs):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        self.base_action = self.base(obs)
        parts = [obs, self.base_action]
        if self.goal_feature:
            parts.append(10 * (obs[:, 25:28] - obs[:, 3:6]))
        if self.task_frame:
            self.frame = push_frame(obs)
            offset = obs[:, 0:3] - obs[:, 3:6]
            parts += [10 * to_frame(offset[:, :2], *self.frame), 10 * offset[:, 2:],
                      10 * (obs[:, 25:27] - obs[:, 3:5]).norm(dim=-1, keepdim=True),
                      10 * to_frame(obs[:, 14:16], *self.frame), 10 * to_frame(obs[:, 20:22], *self.frame)]
        if self.time_feature:
            parts.append(torch.full((len(obs), 1), 1 - self.t / HORIZON))
        return torch.cat(parts, -1)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.t = 0
        return self.augment(obs), info

    def set_attr(self, name, value):
        self.env.set_attr(name, value)

    def step(self, u):
        if self.task_frame:  # x and y of u are along and across the block-goal direction
            forward, left = self.frame
            u = torch.cat([u[:, :1] * forward + u[:, 1:2] * left, u[:, 2:]], -1)
        self.action = (self.base_action + self.scale * u).clamp(-1, 1)
        obs, reward, terminated, truncated, info = self.env.step(self.action.numpy())
        self.t += 1
        return self.augment(obs), torch.as_tensor(reward, dtype=torch.float32), terminated, truncated, info


class ResidualAgent(nn.Module):
    """Actor-critic whose actor head starts at zero, so training starts at the base policy."""

    def __init__(self, init_logstd=-1.0, learn_std=False, time_feature=False, tanh_mean=False, goal_feature=False,
                 task_frame=False):
        super().__init__()
        # tanh_mean keeps the mean inside the [-1, 1] action box: unbounded, from scratch it drifted to |mean| > 1
        # on 15-25% of action components, where every sample is clipped to the same action and PPO learns nothing
        self.tanh_mean = tanh_mean
        self.obs_norm = RunningNorm((OBS_DIM,))
        self.reward_norm = RunningNorm()
        dim = input_dim(time_feature, goal_feature, task_frame)
        self.actor_mean = self.mlp(dim, ACT_DIM, head_std=0.0)
        self.critic = self.mlp(dim, 1, head_std=0.25)
        self.actor_logstd = nn.Parameter(torch.full((1, ACT_DIM), init_logstd), requires_grad=learn_std)

    @staticmethod
    def mlp(in_dim, out_dim, head_std, hidden=256):
        layers = []
        for d in (in_dim, hidden):
            linear = nn.Linear(d, hidden)
            nn.init.kaiming_normal_(linear.weight, nonlinearity="relu")
            nn.init.zeros_(linear.bias)
            layers += [linear, nn.ReLU()]
        head = nn.Linear(hidden, out_dim)
        nn.init.orthogonal_(head.weight, head_std)
        nn.init.zeros_(head.bias)
        return nn.Sequential(*layers, head)

    def normalize(self, x):
        # the base action is already in [-1, 1], and the time feature in [0, 1]
        return torch.cat([self.obs_norm(x[..., :OBS_DIM]), x[..., OBS_DIM:]], -1)

    def get_mean(self, x):
        mean = self.actor_mean(self.normalize(x))
        return torch.tanh(mean) if self.tanh_mean else mean

    def get_action_and_value(self, x, action=None):
        mean = self.get_mean(x)
        x = self.normalize(x)
        dist = Normal(mean, self.actor_logstd.exp().expand_as(mean))
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)
