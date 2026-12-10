import numpy as np
import pytest

from taco.calibrate import np_threshold


def test_np_threshold_bounds_false_fork_rate():
    rng = np.random.default_rng(0)
    n, eps, delta = 2000, 0.05, 0.05
    rank = int(np_threshold(np.arange(n), eps, delta))
    fpr = 1 - np.sort(rng.random((5000, n)), axis=1)[:, rank]
    assert (fpr > eps).mean() <= delta + 0.01


def test_np_threshold_needs_enough_related_turns():
    with pytest.raises(ValueError, match="too few"):
        np_threshold(np.zeros(100), 0.01, 0.05)
