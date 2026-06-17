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


def metropolis_beta(conv: int, n: int, iters: int = 40000, burn: int = 5000):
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


def main():
    ca, na, cb, nb = load_counts()
    pa, pb = ca / na, cb / nb
    print(f"A: {ca}/{na} = {pa:.4f}   B: {cb}/{nb} = {pb:.4f}\n")

    # 1. Conjugate Beta posteriors
    post_a = stats.beta(1 + ca, 1 + na - ca)
    post_b = stats.beta(1 + cb, 1 + nb - cb)
    sa = post_a.rvs(DRAWS, random_state=RNG)
    sb = post_b.rvs(DRAWS, random_state=RNG)
    diff = sb - sa
    p_b_better = float((diff > 0).mean())
    ci = np.percentile(diff * 100, [2.5, 97.5])
    expected_uplift = float(diff.mean() * 100)

    # 2. Metropolis sampler for B, compared to the conjugate mean
    mcmc_b, acc = metropolis_beta(cb, nb)
    print(f"Metropolis sampler (variant B): acceptance {acc:.2f}, "
          f"posterior mean {mcmc_b.mean():.4f} "
          f"vs conjugate {post_b.mean():.4f}\n")

    # 3. Bayesian decision summary
    print("Bayesian result:")
    print(f"  P(B > A)            = {p_b_better:.3f}")
    print(f"  expected uplift     = {expected_uplift:+.2f} pp")
    print(f"  95% credible interval = [{ci[0]:+.2f}, {ci[1]:+.2f}] pp")

    # Posterior predictive check: simulate a fresh B cohort
    pp = RNG.binomial(nb, sb) / nb
    ppc_ci = np.percentile(pp * 100, [2.5, 97.5])

    # Frequentist contrast: two-proportion z-test
    p_pool = (ca + cb) / (na + nb)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / na + 1 / nb))
    z = (pb - pa) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    print(f"\nFrequentist contrast: z = {z:.3f}, p = {p_value:.4f}")
    print("  Bayesian gives P(B>A) directly; the z-test only rejects or "
          "fails to reject H0.")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "metrics.json").write_text(json.dumps({
        "observed": {"A": round(pa, 4), "B": round(pb, 4)},
        "bayesian": {"p_b_better": round(p_b_better, 4),
                     "expected_uplift_pp": round(expected_uplift, 3),
                     "credible_interval_pp": [round(ci[0], 3), round(ci[1], 3)],
                     "ppc_interval_pct": [round(ppc_ci[0], 3), round(ppc_ci[1], 3)]},
        "mcmc": {"acceptance": round(acc, 3),
                 "posterior_mean_B": round(float(mcmc_b.mean()), 4)},
        "frequentist": {"z": round(float(z), 3), "p_value": round(float(p_value), 4)},
    }, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    xs = np.linspace(0.09, 0.16, 500)
    ax[0].plot(xs, post_a.pdf(xs), label="A posterior")
    ax[0].plot(xs, post_b.pdf(xs), label="B posterior")
    ax[0].hist(mcmc_b, bins=80, density=True, alpha=0.3,
               label="B via Metropolis")
    ax[0].set_title("Conjugate posteriors (+ MCMC check)")
    ax[0].set_xlabel("conversion rate"); ax[0].legend()
    ax[1].hist(diff * 100, bins=80, density=True, color="#2c7")
    ax[1].axvline(0, ls="--", color="red")
    ax[1].set_title(f"Posterior of B − A   (P(B>A)={p_b_better:.3f})")
    ax[1].set_xlabel("difference (percentage points)")
    fig.tight_layout()
    fig.savefig(REPORTS / "posteriors.png", dpi=110)
    print(f"\nWrote {REPORTS/'metrics.json'} and {REPORTS/'posteriors.png'}")


if __name__ == "__main__":
    main()
