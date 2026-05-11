from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def ood_auc(in_scores: np.ndarray, ood_scores: np.ndarray) -> float:
    y = np.r_[np.zeros_like(in_scores), np.ones_like(ood_scores)]
    s = np.r_[in_scores, ood_scores]
    return float(roc_auc_score(y, s))
