import collections
import functools
import multiprocessing
import os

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


def default_workers():
    """CPUs this process may use (the Slurm allocation on the cluster, every core locally)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def make_envs(num_envs, parallel=True, num_workers=None, **shift):
    """Vector env without auto-reset: every episode lasts HORIZON steps, so callers reset all envs together.

    parallel runs the envs in at most num_workers processes (default: one per CPU), several envs each. Each
    process costs about 110 MB, so one process per env (gymnasium's AsyncVectorEnv) ran out of memory with
    40 envs and two runs at once. Results do not depend on num_workers: env i is always seeded the same way."""
    fns = [functools.partial(PushEnv, **shift)] * num_envs
    num_workers = min(num_envs, num_workers or default_workers())
    if not parallel or num_workers == 1:  # one worker would only add a process
        return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
    return WorkerVectorEnv(fns, num_workers)


def _worker(conn, fns):
    envs = gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
    try:
        while True:
            command, arg = conn.recv()
            if command == "close":
                break
            try:
                conn.send((True, envs.reset(seed=arg) if command == "reset" else envs.step(arg)))
            except Exception as e:
                conn.send((False, e))
    except (EOFError, KeyboardInterrupt):  # the parent died or was interrupted
        pass
    finally:
        envs.close()


class WorkerVectorEnv(gym.vector.VectorEnv):
    """Like AsyncVectorEnv without auto-reset, but each worker process steps a slice of the envs in turn."""

    def __init__(self, fns, num_workers):
        probe = fns[0]()
        self.single_observation_space, self.single_action_space = probe.observation_space, probe.action_space
        probe.close()
        self.num_envs, self.metadata = len(fns), {"autoreset_mode": gym.vector.AutoresetMode.DISABLED}
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)
        self.slices = np.array_split(np.arange(self.num_envs), num_workers)
        # Workers fork from a clean server process that imported only this module: fork is unsafe once torch has
        # started threads, and spawn would re-import the main script (torch, tensorboard) in every worker.
        ctx = multiprocessing.get_context("forkserver")
        ctx.set_forkserver_preload([__name__])
        self.conns, self.processes = [], []
        for s in self.slices:
            parent, child = ctx.Pipe()
            process = ctx.Process(target=_worker, args=(child, fns[s[0]:s[-1] + 1]), daemon=True)
            process.start()
            child.close()  # so the worker sees EOF if this process dies
            self.conns.append(parent)
            self.processes.append(process)

    def _call(self, command, args):
        for conn, arg in zip(self.conns, args):
            conn.send((command, arg))
        results = []
        for conn in self.conns:
            ok, result = conn.recv()
            if not ok:
                raise result
            results.append(result)
        return results

    @staticmethod
    def _merge_infos(infos):
        return {k: np.concatenate([info[k] for info in infos]) for k in infos[0]}

    def reset(self, *, seed=None, options=None):
        if seed is None or isinstance(seed, int):  # same convention as gymnasium: env i gets seed + i
            seed = [None if seed is None else seed + i for i in range(self.num_envs)]
        results = self._call("reset", [[seed[i] for i in s] for s in self.slices])
        return np.concatenate([obs for obs, _ in results]), self._merge_infos([info for _, info in results])

    def step(self, actions):
        results = self._call("step", [actions[s] for s in self.slices])
        obs, reward, terminated, truncated = (np.concatenate([r[i] for r in results]) for i in range(4))
        return obs, reward, terminated, truncated, self._merge_infos([r[4] for r in results])

    def close_extras(self, **kwargs):
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
