import json

import mujoco
import numpy as np
import pytest
import torch

import analyze
import envs
import evaluate
import ppo
from demos import collect
from envs import ACT_DIM, HORIZON, NOMINAL, OBS_DIM, PushEnv, make_envs, shift_of
from residual import ResidualWrapper


def friction_and_mass(env):
    model = env.unwrapped.model
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in model.geom_bodyid]
    friction = {n: model.geom_friction[i, 0] for i, n in enumerate(names)}  # last geom per body
    return friction, model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "object0")]


def test_friction_and_mass_change_only_the_block_and_table():
    (f0, m0), (f1, m1) = friction_and_mass(PushEnv()), friction_and_mass(PushEnv(friction=0.3, mass=2.5))
    for body in f0:
        expected = 0.3 if body in ("object0", "table0") else 1.0
        assert np.isclose(f1[body], expected * f0[body]), body
    assert np.isclose(m1, 2.5 * m0)


def test_shifts_survive_reset():
    env = PushEnv(friction=0.3, mass=2.5)
    before = friction_and_mass(env)
    env.reset(seed=0)
    env.reset(seed=1)
    after = friction_and_mass(env)
    assert before[0] == after[0] and before[1] == after[1]


def test_delay_executes_actions_late_and_zeros_first():
    env = PushEnv(delay=2)
    executed, step = [], env.env.step
    env.env.step = lambda a: (executed.append(a.copy()), step(a))[1]
    for episode in range(2):  # the queue starts empty again after a reset
        env.reset(seed=episode)
        commanded = [np.full(ACT_DIM, 0.1 * (t + 1), np.float32) for t in range(5)]
        for a in commanded:
            env.step(a)
        got = executed[-5:]
        assert not got[0].any() and not got[1].any()
        assert all(np.array_equal(g, c) for g, c in zip(got[2:], commanded))


def test_no_delay_is_unchanged():
    clean, wrapped = PushEnv(), PushEnv(delay=0)
    a, b = clean.reset(seed=0)[0], wrapped.reset(seed=0)[0]
    action = np.array([0.5, -0.3, 0.1, 0], np.float32)
    for _ in range(5):
        a, b = clean.step(action)[0], wrapped.step(action)[0]
    assert np.array_equal(a, b)


def test_demos_under_a_shift_and_give_up_when_impossible():
    obs, _, _ = collect(1, seed=0, friction=0.5)
    assert obs.shape == (1, HORIZON, 28)
    with pytest.raises(RuntimeError, match="delay=2"):
        collect(5, seed=0, max_attempts=2, delay=2)


def test_jerk_is_zero_for_constant_and_linear_actions():
    for policy in (lambda obs: torch.full((len(obs), ACT_DIM), 0.2), None):
        envs = ResidualWrapper(make_envs(2, parallel=False), lambda obs: torch.zeros(len(obs), ACT_DIM), 1.0)
        if policy is None:  # a ramp has zero second difference
            t = iter(range(HORIZON))
            policy = lambda obs, t=t: torch.full((len(obs), ACT_DIM), 0.01 * next(t))
        out = evaluate.run_episodes(envs, policy, 2, seed=0)
        assert torch.allclose(out["jerk"], torch.zeros(2), atol=1e-6)


def test_evaluate_sweeps_every_combination(tmp_path):
    evaluate.main(evaluate.Args(scripted=True, friction=(1.0, 0.3), delay=(0, 1), num_episodes=2, num_envs=2,
                                out=str(tmp_path / "r.json")))
    rows = json.loads((tmp_path / "r.json").read_text())["results"]
    assert {(r["friction"], r["delay"]) for r in rows} == {(1.0, 0), (1.0, 1), (0.3, 0), (0.3, 1)}
    assert all(r["mass"] == 1.0 and "jerk" in r for r in rows)


def test_worker_processes_do_not_change_results():
    actions = np.random.default_rng(0).uniform(-1, 1, (5, 5, ACT_DIM)).astype(np.float32)
    runs = []
    for envs in (make_envs(5, parallel=False, delay=1), make_envs(5, num_workers=2, delay=1),
                 make_envs(5, num_workers=5, delay=1)):
        obs, _ = envs.reset(seed=[3, 1, 4, 1, 5])
        trace = [obs]
        for a in actions:
            obs, reward, *_ = envs.step(a)
            trace += [obs, reward]
        envs.close()
        runs.append(trace)
    assert all(np.array_equal(x, y) for run in runs[1:] for x, y in zip(runs[0], run))


def test_old_checkpoint_args_are_nominal():
    assert shift_of({"block_noise": 0.01}) == {**NOMINAL, "block_noise": 0.01}


def test_resume_rejects_a_different_shift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="a", num_envs=2, total_timesteps=0, eval_episodes=2, friction=0.5))
    assert json.loads((tmp_path / "runs/a/args.json").read_text())["friction"] == 0.5
    assert len((tmp_path / "runs/a/eval.jsonl").read_text().splitlines()) == 1
    with pytest.raises(ValueError, match="friction"):
        ppo.train(ppo.Args(checkpoint="runs/a/last_ckpt.pt", num_envs=2))


def test_steps_to_threshold_uses_the_last_line_per_step(tmp_path):
    lines = [dict(step=0, success_at_end=0.1), dict(step=100, success_at_end=0.9),
             dict(step=100, success_at_end=0.5), dict(step=200, success_at_end=0.85)]  # resumed at 100
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    steps, success = analyze.read_curve(tmp_path / "eval.jsonl")
    assert analyze.steps_to(steps, success, 0.8) == 200
    assert analyze.steps_to(steps, success, 0.95) is None


def test_analyze_joins_runs_with_base_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for seed, curve in ((1, [0.3, 0.85]), (2, [0.3, 0.5])):
        run = tmp_path / f"runs/res_f_s{seed}"
        run.mkdir(parents=True)
        (run / "args.json").write_text(json.dumps(dict(bc="runs/bc.pt", residual_scale=0.1, friction=0.3)))
        (run / "eval.jsonl").write_text("".join(json.dumps(dict(step=100 * i, success_at_end=s)) + "\n"
                                                for i, s in enumerate(curve)))
    (tmp_path / "results").mkdir()
    shift = {**NOMINAL, "friction": 0.3}
    (tmp_path / "results/bc.json").write_text(json.dumps(dict(
        args=dict(bc="runs/bc.pt"), results=[dict(**shift, success_at_end=0.3), dict(**NOMINAL, success_at_end=0.5)])))
    (tmp_path / "results/res.json").write_text(json.dumps(dict(
        args=dict(checkpoint="runs/res_f_s1/last_ckpt.pt"),
        results=[dict(**shift, success_at_end=0.8, jerk=0.1, residual_norm=0.05)])))
    [row] = analyze.summarize(analyze.Args())
    assert row["group"] == "res_f" and row["p0"] == 0.3 and row["reached"] == "1/2"
    assert row["median_steps_to_threshold"] == np.inf  # one of two seeds never reached it
    assert row["held_out_success"] == 0.8 and row["jerk"] == 0.1


def test_dense_reward_is_minus_distance_and_success_matches_the_sparse_reward():
    actions = np.random.default_rng(1).uniform(-1, 1, (HORIZON, 3, ACT_DIM)).astype(np.float32)
    sparse, dense = make_envs(3, parallel=False), make_envs(3, num_workers=2, reward="dense")
    obs_s, _ = sparse.reset(seed=[7, 8, 9])
    obs_d, _ = dense.reset(seed=[7, 8, 9])
    for a in actions:
        obs_s, r_s, _, _, info_s = sparse.step(a)
        obs_d, r_d, _, _, info_d = dense.step(a)
        assert np.array_equal(obs_s, obs_d)
        assert np.allclose(r_d, -np.linalg.norm(obs_d[:, 3:6] - obs_d[:, 25:28], axis=1), atol=1e-5)
        assert np.array_equal(info_s["is_success"] > 0, r_s == 0)
        assert np.array_equal(info_d["is_success"], info_s["is_success"])
    dense.close()


def test_resume_rejects_a_different_reward(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="a", num_envs=2, total_timesteps=0, eval_episodes=2, reward="dense"))
    with pytest.raises(ValueError, match="reward"):
        ppo.train(ppo.Args(checkpoint="runs/a/last_ckpt.pt", num_envs=2))


def test_staged_reward_rises_through_the_stages():
    goal, block = np.array([1.2, 0.8, 0.42]), np.array([1.3, 0.8, 0.42])  # goal 10 cm in -x of the block
    push_point = block + [envs.PUSH_OFFSET, 0, 0]  # behind the block, on the far side from the goal
    hover = push_point + [0, 0, envs.HOVER]
    rewards = [envs.staged_reward(g, b, goal, False) for g, b in [
        (block - [0.1, 0, 0], block),  # goal side of the block, at its height: where episodes start
        (hover + [0.05, 0.05, 0], block),  # near the hover point
        (hover + [0, 0, 0.01], block),  # above the push point: lined up
        (push_point + [0, 0, 0.02], block),  # descending
        (push_point, block),  # in position
        (push_point - [0.05, 0, 0], block - [0.05, 0, 0]),  # pushed halfway
    ]]
    assert all(0 < a < b for a, b in zip(rewards, rewards[1:])) and rewards[-1] < 1
    assert envs.staged_reward(push_point, goal, goal, True) == 1
    env = PushEnv(reward="staged")
    env.reset(seed=0)
    assert 0 < env.step(np.zeros(ACT_DIM, np.float32))[1] <= 1


def test_curriculum_starts_the_gripper_behind_the_block_and_off_leaves_resets_unchanged():
    plain, curriculum = PushEnv(), PushEnv()
    curriculum.curriculum = 0.0
    moved = 0
    for seed in range(40):
        a, _ = plain.reset(seed=seed)
        b, info = curriculum.reset(seed=seed)
        assert np.allclose(a[3:6], b[3:6], atol=1e-3) and np.array_equal(a[25:], b[25:])  # block and goal stay
        if not info["curriculum"]:
            continue
        moved += 1
        behind, to_block = b[3:5] - b[25:27], b[:2] - b[3:5]  # goal to block, block to gripper
        cos = behind @ to_block / np.linalg.norm(behind) / np.linalg.norm(to_block)
        assert cos > 0.99 and abs(b[2] - a[2]) < 0.01  # behind the block, at the usual height
        low, high = envs.CURRICULUM_DISTANCE
        assert low - 0.01 < np.linalg.norm(to_block) < high + 0.01
    assert moved > 15
    curriculum.curriculum = None
    assert all(np.array_equal(plain.reset(seed=s)[0], curriculum.reset(seed=s)[0]) for s in range(5))


def test_push_reward_rises_toward_success():
    goal, block = np.array([1.2, 0.8, 0.42]), np.array([1.3, 0.8, 0.42])
    push_point = block + [envs.CONTACT_OFFSET, 0, 0]
    rewards = [envs.push_reward(g, b, goal, False) for g, b in [
        (push_point + [0.1, 0.05, 0], block), (push_point + [0.03, 0, 0], block), (push_point, block),
        (push_point - [0.05, 0, 0], block - [0.05, 0, 0])]]
    assert all(0 < a < b for a, b in zip(rewards, rewards[1:])) and rewards[-1] < 1
    assert envs.push_reward(push_point, goal, goal, True) == 1


def test_curriculum_reaches_worker_processes_and_rises(tmp_path, monkeypatch):
    vec = make_envs(4, num_workers=2)
    vec.set_attr("curriculum", 0.0)
    assert "curriculum" in vec.reset(seed=0)[1]
    vec.set_attr("curriculum", None)
    assert "curriculum" not in vec.reset(seed=0)[1]
    vec.close()
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="c", num_envs=4, num_workers=2, total_timesteps=400, eval_episodes=4,
                       curriculum=True, curriculum_target=0.0))  # rises every iteration
    ckpt = torch.load(tmp_path / "runs/c/last_ckpt.pt", weights_only=True)
    assert ckpt["curriculum_level"] == pytest.approx(2 * ppo.Args.curriculum_step)


def test_goal_feature_is_the_block_to_goal_vector_and_trains_and_evaluates(tmp_path, monkeypatch):
    vec = ResidualWrapper(make_envs(2, parallel=False), lambda obs: torch.zeros(len(obs), ACT_DIM), 1.0,
                          time_feature=True, goal_feature=True)
    obs, _ = vec.reset(seed=0)
    assert obs.shape == (2, OBS_DIM + ACT_DIM + 4)
    assert torch.allclose(obs[:, -4:-1], 10 * (obs[:, 25:28] - obs[:, 3:6]))
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="g", num_envs=2, num_workers=1, total_timesteps=100, eval_episodes=2,
                       goal_feature=True, time_feature=True, tanh_mean=True))
    evaluate.main(evaluate.Args(checkpoint="runs/g/last_ckpt.pt", num_episodes=2, num_envs=2, out="r.json"))


def test_task_frame_turns_actions_toward_the_goal():
    vec = ResidualWrapper(make_envs(3, parallel=False), lambda obs: torch.zeros(len(obs), ACT_DIM), 1.0,
                          task_frame=True)
    obs, _ = vec.reset(seed=0)
    to_goal = obs[:, 25:27] - obs[:, 3:5]
    assert torch.allclose(obs[:, -5], 10 * to_goal.norm(dim=-1), atol=1e-5)  # block-goal distance
    vec.step(torch.tensor([[0.5, 0.0, 0.1, 0.0]] * 3))  # forward, along the block-goal direction
    expected = 0.5 * to_goal / to_goal.norm(dim=-1, keepdim=True)
    assert torch.allclose(vec.action[:, :2], expected, atol=1e-5) and torch.allclose(vec.action[:, 2], torch.tensor(0.1))


def test_task_frame_trains_and_evaluates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="f", num_envs=2, num_workers=1, total_timesteps=100, eval_episodes=2,
                       task_frame=True, goal_feature=True, time_feature=True, tanh_mean=True))
    evaluate.main(evaluate.Args(checkpoint="runs/f/last_ckpt.pt", num_episodes=2, num_envs=2, out="r.json"))
