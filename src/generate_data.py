"""Synthetic A/B conversion experiment.

Two variants (A = control, B = treatment) with hidden true conversion rates.
Each visitor is a Bernoulli trial. We write the raw per-visitor outcomes plus
record the ground-truth rates in a comment-free sidecar so the analysis can be
checked against the truth.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "ab_data.csv"
TRUTH = ROOT / "data" / "truth.json"
SEED = 5
N_A, N_B = 5200, 5100
TRUE_A, TRUE_B = 0.118, 0.131   # B is genuinely ~1.3pp better
RNG = np.random.default_rng(SEED)


def main():
    a = RNG.binomial(1, TRUE_A, N_A)
    b = RNG.binomial(1, TRUE_B, N_B)
    df = pd.DataFrame({
        "variant": ["A"] * N_A + ["B"] * N_B,
        "converted": np.r_[a, b],
    })
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    TRUTH.write_text(json.dumps({"true_A": TRUE_A, "true_B": TRUE_B}, indent=2))
    print(f"Wrote {len(df):,} visitors to {OUT}")
    print(f"  observed A: {a.mean():.4f} ({a.sum()}/{N_A})")
    print(f"  observed B: {b.mean():.4f} ({b.sum()}/{N_B})")


if __name__ == "__main__":
    main()
