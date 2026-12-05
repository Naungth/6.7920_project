import numpy as np
import pytest
import torch

import evaluate
import ppo
from envs import ACT_DIM, HORIZON, OBS_DIM, PushEnv, make_envs
from residual import BCPolicy, ResidualAgent, ResidualWrapper, RunningNorm, load_base


def test_untrained_residual_is_exactly_the_base(tmp_path):
    torch.save(BCPolicy().state_dict(), tmp_path / "bc.pt")
    base = load_base(tmp_path / "bc.pt")
    envs, plain = ResidualWrapper(make_envs(2, parallel=False), base, 0.1), make_envs(2, parallel=False)
    agent = ResidualAgent()
    obs, _ = envs.reset(seed=0)
    raw, _ = plain.reset(seed=0)
    for _ in range(HORIZON):
        assert np.array_equal(obs[:, :OBS_DIM].numpy(), raw)
        obs, *_ = envs.step(agent.get_mean(obs).detach())
        raw, _, terminated, truncated, _ = plain.step(base(torch.as_tensor(raw)).numpy())
    assert truncated.all() and not terminated.any()


def test_residual_is_scaled_then_clipped():
    envs = ResidualWrapper(make_envs(1, parallel=False), lambda obs: torch.full((len(obs), ACT_DIM), 0.5), 0.1)
    sent, step = [], envs.env.step
    envs.env.step = lambda a: (sent.append(a), step(a))[1]
    envs.reset(seed=0)
    envs.step(torch.ones(1, ACT_DIM))
    envs.step(torch.full((1, ACT_DIM), 100.0))
    assert np.allclose(sent[0], 0.6) and np.allclose(sent[1], 1.0)


def test_block_noise_only_moves_the_block_consistently():
    clean, noisy = PushEnv(), PushEnv(block_noise=0.02)
    diff = noisy.reset(seed=0)[0] - clean.reset(seed=0)[0]
    assert np.abs(diff[3:6]).min() > 0
    assert np.allclose(diff[3:6], diff[6:9], atol=1e-6)
    assert not np.delete(diff, np.arange(3, 9)).any()


def test_gae_with_lambda_one_is_return_minus_value():
    rewards, values = torch.rand(HORIZON, 3), torch.rand(HORIZON, 3)
    returns = sum(0.9**t * rewards[t] for t in range(HORIZON))
    assert torch.allclose(ppo.compute_gae(rewards, values, 0.9, 1.0)[0], returns - values[0], atol=1e-5)


def test_running_norm_matches_batch_statistics():
    norm, x = RunningNorm((4,)), torch.randn(300, 4) * 3 + 1
    for chunk in x.chunk(7):
        norm.update(chunk)
    assert torch.allclose(norm.mean, x.mean(0), atol=1e-4)
    assert torch.allclose(norm.var, x.var(0, unbiased=False), rtol=1e-3)


def test_resume_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    make = dict(num_envs=2, total_timesteps=400, eval_freq=2, eval_episodes=2, actor_warmup=0)
    saves, save = [], ppo.atomic_save
    monkeypatch.setattr(ppo, "atomic_save", lambda obj, path: (saves.append(path), save(obj, f"{path}.{len(saves)}"), save(obj, path)))
    ppo.train(ppo.Args(exp_name="full", **make))
    middle = next(p for p in sorted(tmp_path.glob("runs/full/last_ckpt.pt.*")) if torch.load(p)["iteration"] == 3)
    ppo.train(ppo.Args(exp_name="resumed", checkpoint=str(middle), **make))
    a, b = (torch.load(f"runs/{r}/last_ckpt.pt")["agent"] for r in ("full", "resumed"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    evaluate.main(evaluate.Args(checkpoint="runs/full/best_ckpt.pt", num_episodes=2, num_envs=2, out="results/r.json"))
    assert (tmp_path / "results/r.json").exists()


def test_resume_rejects_a_different_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="a", num_envs=2, total_timesteps=0, eval_episodes=2))
    with pytest.raises(ValueError, match="block_noise"):
        ppo.train(ppo.Args(checkpoint="runs/a/last_ckpt.pt", num_envs=2, block_noise=0.01))


def test_time_feature_counts_down_and_trains_and_evaluates(tmp_path, monkeypatch):
    envs = ResidualWrapper(make_envs(1, parallel=False), lambda obs: torch.zeros(len(obs), ACT_DIM), 1.0, True)
    obs, _ = envs.reset(seed=0)
    assert obs.shape[-1] == OBS_DIM + ACT_DIM + 1 and obs[0, -1] == 1
    for t in range(HORIZON):
        obs, *_ = envs.step(torch.zeros(1, ACT_DIM))
    assert obs[0, -1] == 0
    monkeypatch.chdir(tmp_path)
    ppo.train(ppo.Args(exp_name="t", num_envs=2, total_timesteps=200, eval_episodes=2, time_feature=True,
                       reward="staged"))
    evaluate.main(evaluate.Args(checkpoint="runs/t/last_ckpt.pt", num_episodes=2, num_envs=2, out="r.json"))
    with pytest.raises(ValueError, match="time_feature"):
        ppo.train(ppo.Args(checkpoint="runs/t/last_ckpt.pt", num_envs=2, reward="staged"))
