from __future__ import annotations

import numpy as np
import pandas as pd


def generate_shg_tokens(latents: pd.DataFrame, seed: int = 42, noise: float = 0.03) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Synthetic symmetry rule: pcu/sql tend to be SHG-active in this toy benchmark.
    active = np.isin(latents["topology"].to_numpy(), ["pcu", "sql"]).astype(float)
    scalar = active * (1.0 - 0.5 * latents["defect_fraction"].to_numpy()) + rng.normal(0, noise, len(latents))
    return pd.DataFrame({"shg_scalar": np.clip(scalar, 0, None)})
