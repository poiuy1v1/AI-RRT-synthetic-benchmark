from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error
from .calibration import empirical_coverage
from .posterior_predictive import posterior_entropy_from_classifier


def summarize_model(model, x_test, y_disc_test, y_cont_test, modality_set: str, target_names: list) -> dict:
    proba = model.topology_proba(x_test)
    y_pred_disc = np.argmax(proba, axis=1)
    samples = model.continuous_samples(x_test)
    mean = samples.mean(axis=0)
    cov = empirical_coverage(samples, y_cont_test, levels=(0.9, 0.95), target_names=target_names)
    entropy = posterior_entropy_from_classifier(proba).mean()
    return {
        "modality_set": modality_set,
        "topology_acc": float(accuracy_score(y_disc_test, y_pred_disc)),
        "continuous_mae": float(mean_absolute_error(y_cont_test, mean)),
        "coverage_90": float(cov[cov.nominal_coverage == 0.9].empirical_coverage.mean()),
        "coverage_95": float(cov[cov.nominal_coverage == 0.95].empirical_coverage.mean()),
        "mean_interval_width_90": float(cov[cov.nominal_coverage == 0.9].mean_interval_width.mean()),
        "posterior_entropy": float(entropy),
    }
