from __future__ import annotations

import numpy as np
import pandas as pd
from .posterior_predictive import gaussian_kl_diag, categorical_kl


def compute_pcm(model, x: np.ndarray, feature_scale: np.ndarray, sigma_grid, n_cases: int = 150, n_perturbations: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = min(n_cases, len(x))
    idx = rng.choice(len(x), size=n, replace=False)
    x0 = x[idx]
    p0 = model.topology_proba(x0)
    m0, v0 = model.continuous_mean_var(x0)
    rows = []
    for sigma in sigma_grid:
        vals = []
        for _ in range(n_perturbations):
            delta = rng.normal(0, sigma, size=x0.shape) * feature_scale
            xp = x0 + delta
            pp = model.topology_proba(xp)
            mp, vp = model.continuous_mean_var(xp)
            kl_disc = categorical_kl(p0, pp)
            kl_cont = gaussian_kl_diag(m0, v0, mp, vp)
            vals.append(kl_disc + kl_cont)
        vals = np.vstack(vals)
        rows.append({"sigma": sigma, "pcm_mean": float(vals.mean()), "pcm_std": float(vals.std())})
    return pd.DataFrame(rows)
