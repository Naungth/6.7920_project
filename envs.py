import collections
import functools

import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

HORIZON = 50
OBS_DIM, ACT_DIM = 28, 4  # 25 proprio/block + 3 goal; FetchPush ignores the 4th action (gripper)

# Dynamics shifts and their nominal values. Every script takes these as flags of the same name.
NOMINAL = dict(
    block_noise=0.0,  # std in metres of Gaussian noise on the observed block position, redrawn every step
    friction=1.0,  # multiplier on the sliding friction of the table and block (the block-table contact)
    mass=1.0,  # multiplier on the block mass and inertia
    delay=0,  # steps between choosing an action and executing it; zeros are executed until then
)


def shift_of(config):
    """The shift in a dict such as vars(args); missing keys are nominal, so older checkpoints load."""
    return {k: type(v)(config.get(k, v)) for k, v in NOMINAL.items()}


def describe(shift):
    """Short label of the non-nominal parts, e.g. 'friction=0.3 delay=1'."""
    return " ".join(f"{k}={v:g}" for k, v in shift.items() if v != NOMINAL[k]) or "nominal"


class PushEnv(gym.Wrapper):
    """FetchPush with a flat (observation, goal) vector and the dynamics shifts in NOMINAL."""

    def __init__(self, block_noise=0.0, friction=1.0, mass=1.0, delay=0):
        gym.register_envs(gymnasium_robotics)
        super().__init__(gym.make("FetchPush-v4", max_episode_steps=HORIZON))
        self.block_noise, self.delay = block_noise, int(delay)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)

        # resets only touch the simulation state, so model changes last for the life of the env
        model, data = self.unwrapped.model, self.unwrapped.data
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object0")
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "table0")
        # MuJoCo takes the larger friction of the two geoms, so scaling both changes the block-table contact
        # by exactly `friction` and leaves the fingers (friction 1) gripping the block as before
        for geom in np.flatnonzero(np.isin(model.geom_bodyid, [body, table])):
            model.geom_friction[geom, 0] *= friction
        model.body_mass[body] *= mass
        model.body_inertia[body] *= mass
        mujoco.mj_setConst(model, data)

    def flatten(self, obs):
        flat = np.concatenate([obs["observation"], obs["desired_goal"]])
        if self.block_noise > 0:
            noise = self.unwrapped.np_random.normal(0, self.block_noise, 3)
            flat[3:6] += noise  # block position
            flat[6:9] += noise  # block relative to gripper; same noise, or the true position leaks
        return flat.astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pending = collections.deque([np.zeros(ACT_DIM, np.float32)] * self.delay)
        return self.flatten(obs), info

    def step(self, action):
        self.pending.append(np.asarray(action, np.float32))
        obs, reward, terminated, truncated, info = self.env.step(self.pending.popleft())
        return self.flatten(obs), reward, terminated, truncated, info


def make_envs(num_envs, parallel=True, **shift):
    """Vector env without auto-reset: every episode lasts HORIZON steps, so callers reset all envs together."""
    fns = [functools.partial(PushEnv, **shift)] * num_envs
    cls = gym.vector.AsyncVectorEnv if parallel else gym.vector.SyncVectorEnv
    return cls(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
