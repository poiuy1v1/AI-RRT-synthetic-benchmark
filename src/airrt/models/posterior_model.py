from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


@dataclass
class PosteriorSurrogate:
    classifier: object
    regressors: list
    ood_model: object
    target_names: list

    def topology_proba(self, x: np.ndarray) -> np.ndarray:
        return self.classifier.predict_proba(x)

    def continuous_samples(self, x: np.ndarray) -> np.ndarray:
        preds = [reg.predict(x) for reg in self.regressors]
        return np.stack(preds, axis=0)  # ensemble, samples, dims

    def continuous_mean_var(self, x: np.ndarray):
        s = self.continuous_samples(x)
        mean = s.mean(axis=0)
        var = s.var(axis=0) + 1e-6
        return mean, var

    def ood_score(self, x: np.ndarray) -> np.ndarray:
        # Higher means more anomalous.
        return -self.ood_model.decision_function(x)


def train_posterior_surrogate(x_train: np.ndarray, y_disc_train: np.ndarray, y_cont_train: np.ndarray, seed: int = 42, n_estimators: int = 80, min_samples_leaf: int = 3, target_names: list | None = None) -> PosteriorSurrogate:
    clf = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, random_state=seed, class_weight="balanced")
    )
    clf.fit(x_train, y_disc_train)

    regressors = []
    # Bootstrap ensemble for approximate posterior samples over continuous latents.
    rng = np.random.default_rng(seed)
    for k in range(8):
        idx = rng.integers(0, len(x_train), len(x_train))
        reg = make_pipeline(
            StandardScaler(),
            RandomForestRegressor(n_estimators=max(8, n_estimators // 2), min_samples_leaf=min_samples_leaf, random_state=seed + 100 + k)
        )
        reg.fit(x_train[idx], y_cont_train[idx])
        regressors.append(reg)

    ood = make_pipeline(StandardScaler(), IsolationForest(n_estimators=60, random_state=seed, contamination=0.10))
    ood.fit(x_train)
    return PosteriorSurrogate(clf, regressors, ood, target_names or [])
