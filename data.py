"""Data loading + feature prep.

Uses the real Kaggle file (creditcard.csv) if it sits next to this script.
Otherwise falls back to a synthetic stand-in with the SAME schema
(Time, V1..V28, Amount, Class), so the whole app runs either way.
"""
from pathlib import Path

import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATS = V_COLS + ["Amount_log", "Hour"]


def make_synthetic(n=90_000, fraud_rate=0.004, seed=42):
    rng = np.random.default_rng(seed)

    # PCA-like components: variance shrinks from V1 to V28
    sd = np.linspace(1.9, 0.35, 28)
    X = rng.normal(0, sd, size=(n, 28))
    y = (rng.random(n) < fraud_rate).astype(int)
    fi = np.where(y == 1)[0]

    # three fraud archetypes
    kind = rng.choice(["A", "B", "C"], size=len(fi), p=[0.5, 0.25, 0.25])
    strong = {14: -3.2, 12: -2.8, 10: -2.4, 17: -2.4, 3: -2.0, 4: 2.0, 11: 1.8, 7: -1.6}
    shape_b = {1: 2.2, 2: 1.8, 5: -1.8, 7: 2.0, 9: -1.5}
    for j, k in zip(fi, kind):
        if k == "A":
            for v, s in strong.items():
                X[j, v - 1] += s + rng.normal(0, 0.9)
        elif k == "B":
            for v, s in shape_b.items():
                X[j, v - 1] += s + rng.normal(0, 0.9)
        else:  # stealth: half-strength version of A
            for v, s in strong.items():
                X[j, v - 1] += 0.5 * s + rng.normal(0, 0.9)

    # amounts: card-testing frauds are tiny, others larger than normal
    amount = np.clip(rng.lognormal(3.3, 1.4, n), 0.5, 8000)
    for j, k in zip(fi, kind):
        if k == "A":
            amount[j] = rng.lognormal(4.8, 1.2)
        elif k == "B":
            amount[j] = rng.lognormal(1.2, 0.6)
        else:
            amount[j] = rng.lognormal(3.8, 1.3)

    # time over two days; fraud skews to the night hours
    t = rng.uniform(0, 172_800, n)
    night = rng.random(len(fi)) < 0.4
    t[fi[night]] = rng.integers(0, 2, night.sum()) * 86_400 + rng.uniform(0, 6 * 3600, night.sum())

    df = pd.DataFrame(X, columns=V_COLS)
    df.insert(0, "Time", t)
    df["Amount"] = np.round(amount, 2)
    df["Class"] = y
    return df.sort_values("Time").reset_index(drop=True)


def load_data(path="creditcard.csv"):
    p = Path(path)
    if p.exists():
        return pd.read_csv(p), "real"
    return make_synthetic(), "synthetic"


def prep(df):
    """Model features: V1..V28 + log(Amount) + hour of day."""
    X = df[V_COLS].copy()
    X["Amount_log"] = np.log1p(df["Amount"].values)
    X["Hour"] = (df["Time"].values / 3600) % 24
    return X[FEATS]