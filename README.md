# 🎲 Bayesian A/B Testing

![CI](https://github.com/Saikushal185/bayesian-inference-ab/actions/workflows/ci.yml/badge.svg)

A Bayesian take on the A/B test that answers the question stakeholders actually
ask — *"what's the probability B is better, and by how much?"* — using a
**conjugate Beta-Binomial** posterior, a **from-scratch Metropolis MCMC**
sampler as the non-conjugate fallback, and a side-by-side **frequentist z-test**
for contrast.

## What this project demonstrates
- **Conjugate inference** — Beta(1,1) prior + Binomial likelihood gives a
  closed-form Beta posterior; no library black box.
- **MCMC from scratch** — a Metropolis random-walk sampler re-derives variant
  B's posterior and matches the analytic answer (the method you reach for when
  conjugacy doesn't exist).
- **Decision-ready outputs** — P(B > A), expected uplift, a 95% **credible
  interval**, and a **posterior-predictive check**.
- **Bayesian vs frequentist** — the same data through a two-proportion z-test,
  highlighting what each framework can and can't say.

## Demo

```text
$ python3 src/bayesian.py
A: 609/5200 = 0.1171   B: 676/5100 = 0.1325

Metropolis sampler (variant B): acceptance 0.75, posterior mean 0.1326 vs conjugate 0.1327

Bayesian result:
  P(B > A)            = 0.991
  expected uplift     = +1.55 pp
  95% credible interval = [+0.27, +2.82] pp

Frequentist contrast: z = 2.370, p = 0.0178
```

There's a **99.1% posterior probability that B beats A**, with a credible
interval that excludes zero — a directly actionable statement, where the z-test
only offers "p = 0.018, reject H₀". The Metropolis sampler lands on the same
posterior mean as the conjugate solution, validating the MCMC.
`reports/posteriors.png` shows both posteriors and the posterior of B − A.

## Methods

| Method | Where | Idea |
|---|---|---|
| Conjugate Beta | `src/bayesian.py` | closed-form Beta(1+conv, 1+fail) posterior |
| Metropolis MCMC | `src/bayesian.py` | random-walk sampler, no conjugacy needed |
| Posterior predictive | `src/bayesian.py` | simulate a fresh cohort to check fit |
| Two-proportion z-test | `src/bayesian.py` | the classical contrast |

## Project structure
```
bayesian-inference-ab/
├── data/
│   ├── ab_data.csv         # generated per-visitor outcomes
│   └── truth.json          # hidden true conversion rates
├── src/
│   ├── generate_data.py    # Bernoulli A/B experiment
│   └── bayesian.py         # conjugate + Metropolis MCMC + z-test, plots
├── reports/                # metrics.json, posteriors.png
├── requirements.txt
├── torun.txt
└── license.md
```

## Run it
```bash
./run.sh        # or see torun.txt
```

**Production swap**: move to PyMC/Stan for hierarchical and multi-variant tests,
add a decision rule on expected loss, and run sequentially with proper
always-valid stopping instead of a fixed horizon.
