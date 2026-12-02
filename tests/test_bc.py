import numpy as np
import torch

from bc import Args, train_bc
from demos import collect
from envs import ACT_DIM, HORIZON, OBS_DIM
from residual import load_base


def test_demos_are_reproducible_and_bounded():
    obs, actions, attempts = collect(3, seed=0)
    assert obs.shape == (3, HORIZON, OBS_DIM) and actions.shape == (3, HORIZON, ACT_DIM)
    assert np.abs(actions).max() <= 1 and attempts <= 4
    assert np.array_equal(collect(3, seed=0)[0], obs)


def test_bc_fits_the_demos_and_loads_as_the_base(tmp_path):
    obs, actions, _ = collect(3, seed=0)
    policy, _ = train_bc(obs, actions, Args(steps=500))
    torch.save(policy.state_dict(), tmp_path / "bc.pt")
    predicted = load_base(tmp_path / "bc.pt")(torch.as_tensor(obs).flatten(0, 1)).numpy()
    assert ((predicted - actions.reshape(-1, ACT_DIM)) ** 2).mean() < 0.1 * actions.var()
