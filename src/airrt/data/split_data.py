from __future__ import annotations

import numpy as np
import pandas as pd


def assign_splits(df: pd.DataFrame, seed: int = 42, test_fraction: float = 0.20, calibration_fraction: float = 0.15) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    splits = np.full(len(out), "train", dtype=object)
    idx = np.arange(len(out))
    rng.shuffle(idx)
    n_test = int(len(out) * test_fraction)
    n_cal = int(len(out) * calibration_fraction)
    splits[idx[:n_test]] = "test"
    splits[idx[n_test:n_test + n_cal]] = "calibration"
    out["split"] = splits
    return out
