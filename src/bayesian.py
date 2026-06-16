"""Bayesian A/B test: conjugate posterior, MCMC, and a frequentist contrast.

For a Beta(1,1) prior on each variant's conversion rate, the posterior is
Beta(1+conversions, 1+failures) — closed form. We:

  1. Derive the conjugate Beta posteriors analytically.
  2. Re-derive variant B's posterior with a from-scratch Metropolis sampler to
     show MCMC recovers the same thing when no conjugacy is available.
  3. Report the Bayesian answers a stakeholder actually wants —
     P(B > A), expected uplift, 95% credible interval, and a posterior-
     predictive check — alongside the classical two-proportion z-test.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ab_data.csv"
REPORTS = ROOT / "reports"
RNG = np.random.default_rng(5)
DRAWS = 200_000


def load_counts():
    import pandas as pd
    df = pd.read_csv(DATA)
    g = df.groupby("variant")["converted"].agg(["sum", "count"])
    return (int(g.loc["A", "sum"]), int(g.loc["A", "count"]),
            int(g.loc["B", "sum"]), int(g.loc["B", "count"]))


def metropolis_beta(conv, n, iters=40000, burn=5000):
    """Sample the posterior of a conversion rate via Metropolis (uniform prior).

    log-likelihood = conv*log(p) + (n-conv)*log(1-p); proposal = Gaussian walk.
    """
    def log_post(p):
        if p <= 0 or p >= 1:
            return -np.inf
        return conv * np.log(p) + (n - conv) * np.log(1 - p)

    p = conv / n
    lp = log_post(p)
    samples = np.empty(iters)
    accept = 0
    for i in range(iters):
        prop = p + RNG.normal(0, 0.004)
        lprop = log_post(prop)
        if np.log(RNG.random()) < lprop - lp:
            p, lp = prop, lprop
            accept += 1
        samples[i] = p
    return samples[burn:], accept / iters
