from __future__ import annotations

import numpy as np
import pandas as pd

TOPOLOGIES = ["fcu", "pcu", "dia", "sql"]


def generate_latents(n_samples: int, seed: int = 42, ood: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topo_ids = rng.integers(0, len(TOPOLOGIES), size=n_samples)

    # Topology-dependent means create an identifiable but non-trivial synthetic structure.
    topo_offsets = np.array([0.0, 0.8, -0.5, 1.3])
    base = topo_offsets[topo_ids]

    a = rng.normal(18.0 + 1.2 * base, 0.8, n_samples)
    b = rng.normal(18.0 + 0.8 * base, 0.9, n_samples)
    c = rng.normal(18.0 + 1.0 * base, 0.7, n_samples)
    pore = np.clip(rng.normal(1.2 + 0.22 * base, 0.18, n_samples), 0.4, None)
    surface = np.clip(900 + 650 * pore + rng.normal(0, 120, n_samples), 200, None)
    defect = np.clip(rng.beta(2, 12, n_samples) + 0.04 * (topo_ids == 2), 0, 0.45)

    if ood:
        # Domain-shifted latent regime: inflated defects and shifted pore/surface relation.
        pore = np.clip(pore + rng.normal(0.25, 0.12, n_samples), 0.4, None)
        defect = np.clip(defect + rng.normal(0.18, 0.05, n_samples), 0, 0.65)
        surface = np.clip(surface - 250 * defect + rng.normal(0, 160, n_samples), 100, None)

    df = pd.DataFrame({
        "sample_id": [f"{'OOD' if ood else 'S'}_{i:05d}" for i in range(n_samples)],
        "topology_id": topo_ids,
        "topology": [TOPOLOGIES[i] for i in topo_ids],
        "a": a,
        "b": b,
        "c": c,
        "pore_diameter": pore,
        "surface_area": surface,
        "defect_fraction": defect,
        "is_ood": int(ood),
    })
    return df
