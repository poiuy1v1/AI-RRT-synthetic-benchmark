from __future__ import annotations

import numpy as np
import pandas as pd


def generate_isotherm_tokens(latents: pd.DataFrame, n_points: int = 10, seed: int = 42, noise: float = 0.06) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pressures = np.geomspace(0.01, 1.0, n_points)
    rows = []
    for _, r in latents.iterrows():
        qmax = 0.004 * r.surface_area * (1 - 0.35 * r.defect_fraction)
        k = 1.5 + 1.2 * r.pore_diameter
        uptake = qmax * (k * pressures) / (1 + k * pressures)
        uptake += rng.normal(0, noise * max(qmax, 1.0), size=n_points)
        uptake = np.clip(uptake, 0, None)
        rows.append({f"iso_uptake_{i}": uptake[i] for i in range(n_points)})
    return pd.DataFrame(rows)
