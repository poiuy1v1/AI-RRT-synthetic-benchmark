from __future__ import annotations

import numpy as np


def categorical_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(p, eps, 1)
    q = np.clip(q, eps, 1)
    return np.sum(p * (np.log(p) - np.log(q)), axis=1)


def gaussian_kl_diag(m0: np.ndarray, v0: np.ndarray, m1: np.ndarray, v1: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v0 = np.maximum(v0, eps)
    v1 = np.maximum(v1, eps)
    return 0.5 * np.sum(np.log(v1 / v0) + (v0 + (m0 - m1) ** 2) / v1 - 1, axis=1)


def posterior_entropy_from_classifier(proba: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    p = np.clip(proba, eps, 1)
    return -np.sum(p * np.log(p), axis=1)
