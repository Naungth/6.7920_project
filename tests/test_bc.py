import numpy as np

from demos import collect
from envs import ACT_DIM, HORIZON, OBS_DIM


def test_demos_are_reproducible_and_bounded():
    obs, actions, attempts = collect(3, seed=0)
    assert obs.shape == (3, HORIZON, OBS_DIM) and actions.shape == (3, HORIZON, ACT_DIM)
    assert np.abs(actions).max() <= 1 and attempts <= 4
    assert np.array_equal(collect(3, seed=0)[0], obs)
