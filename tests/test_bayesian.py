"""Sanity checks for the Bayesian A/B analysis."""
import numpy as np
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bayesian import metropolis_beta


def test_metropolis_recovers_conjugate_mean():
    conv, n = 676, 5100
    samples, acc = metropolis_beta(conv, n, iters=20000, burn=4000)
    conjugate_mean = (1 + conv) / (2 + n)
    assert abs(samples.mean() - conjugate_mean) < 5e-3
    assert 0.2 < acc < 0.95


def test_credible_interval_excludes_zero_when_b_better():
    rng = np.random.default_rng(0)
    a = stats.beta(1 + 609, 1 + 5200 - 609).rvs(50000, random_state=rng)
    b = stats.beta(1 + 676, 1 + 5100 - 676).rvs(50000, random_state=rng)
    lo, hi = np.percentile((b - a) * 100, [2.5, 97.5])
    assert lo > 0
