from __future__ import annotations

import numpy as np
import pandas as pd


def empirical_coverage(samples: np.ndarray, y_true: np.ndarray, levels=(0.5, 0.8, 0.9, 0.95), target_names=None) -> pd.DataFrame:
    # samples shape: n_ensemble, n_cases, n_dims
    target_names = target_names or [f"z{i}" for i in range(y_true.shape[1])]
    rows = []
    for level in levels:
        lo_q = (1 - level) / 2
        hi_q = 1 - lo_q
        lo = np.quantile(samples, lo_q, axis=0)
        hi = np.quantile(samples, hi_q, axis=0)
        inside = (y_true >= lo) & (y_true <= hi)
        width = hi - lo
        for j, name in enumerate(target_names):
            rows.append({
                "target": name,
                "nominal_coverage": level,
                "empirical_coverage": float(inside[:, j].mean()),
                "mean_interval_width": float(width[:, j].mean()),
            })
    return pd.DataFrame(rows)
