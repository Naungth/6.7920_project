import functools

import gymnasium as gym
import gymnasium_robotics
import numpy as np

HORIZON = 50
OBS_DIM, ACT_DIM = 28, 4  # 25 proprio/block + 3 goal; FetchPush ignores the 4th action (gripper)


class PushEnv(gym.Wrapper):
    """FetchPush with a flat (observation, goal) vector and optional noise on the observed block position."""

    def __init__(self, block_noise=0.0):
        gym.register_envs(gymnasium_robotics)
        super().__init__(gym.make("FetchPush-v4", max_episode_steps=HORIZON))
        self.block_noise = block_noise  # std in metres, redrawn every step
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

    def flatten(self, obs):
        flat = np.concatenate([obs["observation"], obs["desired_goal"]])
        if self.block_noise > 0:
            noise = self.unwrapped.np_random.normal(0, self.block_noise, 3)
            flat[3:6] += noise  # block position
            flat[6:9] += noise  # block relative to gripper; same noise, or the true position leaks
        return flat.astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.flatten(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.flatten(obs), reward, terminated, truncated, info


def make_envs(num_envs, block_noise=0.0, parallel=True):
    """Vector env without auto-reset: every episode lasts HORIZON steps, so callers reset all envs together."""
    fns = [functools.partial(PushEnv, block_noise)] * num_envs
    cls = gym.vector.AsyncVectorEnv if parallel else gym.vector.SyncVectorEnv
    return cls(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
