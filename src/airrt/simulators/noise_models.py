from __future__ import annotations

import numpy as np


def gaussian_noise(rng: np.random.Generator, shape, scale: float):
    return rng.normal(0.0, scale, shape)


def feature_noise_scale(x: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    return np.maximum(np.std(x, axis=0), floor)
