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


REWARDS = ("sparse", "dense", "staged", "push")
CURRICULUM_NOMINAL = 0.25  # share of training episodes left as they are while the curriculum is on
CURRICULUM_DISTANCE = (0.07, 0.15)  # range of the gripper's distance from the block in a curriculum episode
TABLE_MARGIN = 0.05  # curriculum starts keep the gripper at least this far inside the table edges
# where the gripper descends, behind the block centre, as the scripted controller does: with half the 5 cm block
# and a finger, 5.5 cm left too little room for a few cm of error, and descending knocked the block away
PUSH_OFFSET = 0.07
HOVER = 0.07  # height above the block to travel at, so the gripper goes over the block instead of into it
ALIGNED = 0.03  # gripper within this of the push point in xy counts as lined up to descend
REACHED = 0.04  # gripper within this of the push point counts as in position to push


def staged_reward(gripper, block, goal, success):
    """Shaped reward in [0, 1] that follows the scripted controller's plan, each stage worth more than the last:
    reach a point HOVER above the push point (behind the block, on the far side from the goal), then descend to it,
    then (only while there) move the block to the goal; 1 on success. The gripper starts at block height on the
    goal side of the block in almost every episode, so a reward for the push point alone (ManiSkill's PushCube)
    leads it into the block, which pushes the block away; that version did not learn in 1M steps."""
    if success:
        return 1.0
    to_goal = goal[:2] - block[:2]
    push_point = np.append(block[:2] - PUSH_OFFSET * to_goal / max(np.linalg.norm(to_goal), 1e-6), block[2])
    if np.linalg.norm(gripper[:2] - push_point[:2]) > ALIGNED:
        # tanh(10 d): steep within a few cm, where the policy has to line up precisely
        return (1 - np.tanh(10 * np.linalg.norm(gripper - push_point - [0, 0, HOVER]))) / 4
    # lined up: keep lining up (descending with a few cm of sideways error clips the block and knocks it away),
    # and descend
    xy = np.linalg.norm(gripper[:2] - push_point[:2])
    reward = 1 + 0.5 * (1 - np.tanh(20 * xy)) + 0.5 * (1 - np.tanh(10 * abs(gripper[2] - push_point[2])))
    if np.linalg.norm(gripper - push_point) < REACHED:
        reward += 1 + (1 - np.tanh(5 * np.linalg.norm(goal - block)))
    return reward / 4


CONTACT_OFFSET = 0.044  # where the gripper sits behind the block centre while the scripted controller pushes
IN_CONTACT = 0.03  # gripper within this of that point counts as pushing


def push_reward(gripper, block, goal, success):
    """Reward in [0, 1] in the style of ManiSkill's PushCube: approach the contact point (touching the block on the
    far side from the goal, at block height), and while there, move the block to the goal, weighted triple; 1 on
    success. The block term is half 1 - tanh(5 d), steep near the goal, and half linear out to 30 cm: tanh alone is
    nearly flat for far goals, and PPO reached the block but did not push it when the goal was 15-30 cm away. The contact point is where pushing holds the gripper: with the target 7 cm behind the block instead,
    pushing cost more reach reward than moving the block earned, and PPO learned to wait behind the block. (Not
    gating the block term on contact learned less in a pilot.) Going straight for the contact point runs into the
    block from the usual start, so this is meant for --curriculum."""
    if success:
        return 1.0
    to_goal = goal[:2] - block[:2]
    contact = np.append(block[:2] - CONTACT_OFFSET * to_goal / max(np.linalg.norm(to_goal), 1e-6), block[2])
    reward = 1 - np.tanh(5 * np.linalg.norm(gripper - contact))
    if np.linalg.norm(gripper - contact) < IN_CONTACT:
        distance = np.linalg.norm(goal - block)
        reward += 3 * (0.5 * (1 - np.tanh(5 * distance)) + 0.5 * (1 - min(distance, 0.3) / 0.3))
    return reward / 4


class PushEnv(gym.Wrapper):
    """FetchPush with a flat (observation, goal) vector and the dynamics shifts in NOMINAL.

    reward: "sparse" is -1 until the block is within 5 cm of the goal, then 0; "dense" is minus the block-goal
    distance in metres (FetchPushDense); "staged" is staged_reward; "push" is push_reward. Success is info["is_success"] for all three."""

    def __init__(self, block_noise=0.0, friction=1.0, mass=1.0, delay=0, reward="sparse"):
        if reward not in REWARDS:
            raise ValueError(f"reward is {reward!r}, not one of {REWARDS}")
        gym.register_envs(gymnasium_robotics)
        super().__init__(gym.make("FetchPushDense-v4" if reward == "dense" else "FetchPush-v4",
                                  max_episode_steps=HORIZON))
        self.block_noise, self.delay, self.reward = block_noise, int(delay), reward
        self.curriculum = None  # start-state curriculum level in [0, 1], set by ppo.py; None leaves resets as is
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
        mujoco.mj_forward(model, data)
        [top] = np.flatnonzero(model.geom_bodyid == table)
        self.table = (data.geom_xpos[top, :2] - model.geom_size[top, :2] + TABLE_MARGIN,
                      data.geom_xpos[top, :2] + model.geom_size[top, :2] - TABLE_MARGIN)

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
        if self.curriculum is not None:
            moved = self.place_gripper(obs) if self.unwrapped.np_random.uniform() >= CURRICULUM_NOMINAL else None
            info["curriculum"] = moved is not None
            obs = obs if moved is None else moved
        return self.flatten(obs), info

    def place_gripper(self, obs):
        """Start-state curriculum: before the episode starts, move the gripper (over the block, so the block stays
        put) to block height at a random distance in CURRICULUM_DISTANCE from the block, at an angle from straight
        behind it (the far side from the goal) of up to curriculum * 180 degrees. At 0 the policy only has to push;
        at 1 the angle is uniform, which includes the usual start, with the gripper on the goal side of the block.
        The episode then runs its full HORIZON steps. None if the spot is off the table."""
        env = self.unwrapped
        block, goal = obs["observation"][3:6], obs["desired_goal"]
        behind = (block[:2] - goal[:2]) / max(np.linalg.norm(block[:2] - goal[:2]), 1e-6)
        angle = env.np_random.uniform(-1, 1) * self.curriculum * np.pi
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        xy = block[:2] + env.np_random.uniform(*CURRICULUM_DISTANCE) * rotation @ behind
        low, high = self.table
        if not np.all((low <= xy) & (xy <= high)):
            return None
        gripper = obs["observation"][:3]
        target = np.append(xy, gripper[2])
        for waypoint, tolerance in ((gripper + [0, 0, 0.1], 0.01), (target + [0, 0, 0.1], 0.01), (target, 0.005)):
            for _ in range(30):  # proportional control with ordinary actions, outside the episode's step count
                error = waypoint - gripper
                if np.linalg.norm(error) < tolerance:
                    break
                gripper = env.step(np.append(np.clip(20 * error, -1, 1), 0).astype(np.float32))[0]["observation"][:3]
        return env._get_obs()

    def step(self, action):
        self.pending.append(np.asarray(action, np.float32))
        obs, reward, terminated, truncated, info = self.env.step(self.pending.popleft())
        if self.reward in ("staged", "push"):  # from the true positions, before any observation noise
            reward = (staged_reward if self.reward == "staged" else push_reward)(obs["observation"][:3], obs["observation"][3:6], obs["desired_goal"],
                                   info["is_success"])
        return self.flatten(obs), reward, terminated, truncated, info


def default_workers():
    """CPUs this process may use (the Slurm allocation on the cluster, every core locally)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def make_envs(num_envs, parallel=True, num_workers=None, reward="sparse", **shift):
    """Vector env without auto-reset: every episode lasts HORIZON steps, so callers reset all envs together.

    parallel runs the envs in at most num_workers processes (default: one per CPU), several envs each. Each
    process costs about 110 MB, so one process per env (gymnasium's AsyncVectorEnv) ran out of memory with
    40 envs and two runs at once. Results do not depend on num_workers: env i is always seeded the same way."""
    fns = [functools.partial(PushEnv, reward=reward, **shift)] * num_envs
    if not parallel:
        return gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
    return WorkerVectorEnv(fns, min(num_envs, num_workers or default_workers()))


def _worker(conn, fns):
    envs = gym.vector.SyncVectorEnv(fns, autoreset_mode=gym.vector.AutoresetMode.DISABLED)
    try:
        while True:
            command, arg = conn.recv()
            if command == "close":
                break
            try:
                if command == "set_attr":
                    conn.send((True, envs.set_attr(*arg)))
                    continue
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

    def set_attr(self, name, value):
        """Set an attribute of every env to the same value."""
        self._call("set_attr", [(name, value)] * len(self.conns))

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
