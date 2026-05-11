from __future__ import annotations

import numpy as np
import pandas as pd


def generate_pxrd_tokens(latents: pd.DataFrame, n_peaks: int = 8, seed: int = 42, peak_shift: float = 0.04, intensity_noise: float = 0.05) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, r in latents.iterrows():
        cell_scale = (r.a + r.b + r.c) / 3.0
        base_positions = np.linspace(6.0, 32.0, n_peaks)
        topo_factor = 0.20 * r.topology_id
        positions = base_positions + topo_factor + 3.0 / np.sqrt(cell_scale) + rng.normal(0, peak_shift, n_peaks)
        intensities = np.abs(np.sin(base_positions / 5.0 + r.pore_diameter) + 0.3 * r.topology_id)
        intensities = intensities * (1 - 0.65 * r.defect_fraction) + rng.normal(0, intensity_noise, n_peaks)
        intensities = np.clip(intensities, 0, None)
        row = {f"pxrd_peak_pos_{i}": positions[i] for i in range(n_peaks)}
        row.update({f"pxrd_peak_int_{i}": intensities[i] for i in range(n_peaks)})
        rows.append(row)
    return pd.DataFrame(rows)
