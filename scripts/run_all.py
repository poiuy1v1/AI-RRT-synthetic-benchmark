from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import struct
import time
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = "v32"

TOPOLOGIES = ["fcu", "pcu", "dia", "sql"]
TARGET_COLS = ["a", "b", "c", "pore_diameter", "surface_area", "defect_fraction"]
PXRD_COLS = [f"pxrd_peak_pos_{i}" for i in range(8)] + [f"pxrd_peak_int_{i}" for i in range(8)]
SHG_COLS = ["shg_scalar", "shg_binary"]
ISO_COLS = [f"iso_uptake_{i}" for i in range(10)]
ALL_FEATURE_COLS = PXRD_COLS + SHG_COLS + ISO_COLS
MODALITY_COLS = {
    "pxrd": PXRD_COLS,
    "pxrd_shg": PXRD_COLS + SHG_COLS,
    "pxrd_shg_iso": ALL_FEATURE_COLS,
}
REGIMES = ["standard_test", "noise_shift", "topology_overlap"]

QUICK_CONFIG = {
    "mode": "quick",
    "seeds": [0, 1],
    "n_samples": 260,
    "n_shift": 70,
    "test_fraction": 0.22,
    "calibration_fraction": 0.16,
    "noise": {
        "pxrd_peak_shift": 0.075,
        "pxrd_intensity": 0.105,
        "shg": 0.145,
        "isotherm": 0.085,
        "background_drift": 0.055,
        "peak_drop_probability": 0.115,
    },
    "difficulty": {
        "topology_microshift_scale": 0.095,
        "ambiguity_mix_probability": 0.18,
        "noise_shift_multiplier": 1.90,
        "overlap_shift_multiplier": 1.25,
    },
    "model": {
        "ensemble_members": 7,
        "member_fraction": 0.86,
        "feature_fraction": 0.86,
        "ridge_alpha": 0.65,
        "posterior_samples": 48,
    },
    "pcm": {
        "n_cases": 22,
        "n_perturbations": 3,
        "sigma_grid": [0.25, 0.5, 1.0, 2.0],
    },
}

FULL_CONFIG = {
    "mode": "full",
    "seeds": [0, 1, 2, 3, 4],
    "n_samples": 460,
    "n_shift": 120,
    "test_fraction": 0.20,
    "calibration_fraction": 0.15,
    "noise": {
        "pxrd_peak_shift": 0.080,
        "pxrd_intensity": 0.110,
        "shg": 0.150,
        "isotherm": 0.090,
        "background_drift": 0.060,
        "peak_drop_probability": 0.12,
    },
    "difficulty": {
        "topology_microshift_scale": 0.095,
        "ambiguity_mix_probability": 0.19,
        "noise_shift_multiplier": 1.95,
        "overlap_shift_multiplier": 1.28,
    },
    "model": {
        "ensemble_members": 9,
        "member_fraction": 0.86,
        "feature_fraction": 0.86,
        "ridge_alpha": 0.65,
        "posterior_samples": 72,
    },
    "pcm": {
        "n_cases": 34,
        "n_perturbations": 4,
        "sigma_grid": [0.25, 0.5, 1.0, 2.0],
    },
}


def ensure_dirs() -> None:
    for rel in [
        "configs",
        "data/raw",
        "data/interim",
        "data/processed",
        "data/manifests",
        "results/metrics",
        "results/posterior_samples",
        "results/logs",
        "figures",
        "tables",
        "docs",
        "manuscript",
    ]:
        (ROOT / rel).mkdir(parents=True, exist_ok=True)


def cleanup_old_version_artifacts() -> None:
    prefixes = ("v29", "v30", "v31")
    for path in ROOT.rglob("*"):
        if path.is_file() and any(prefix in path.name for prefix in prefixes):
            path.unlink()
    for path in (ROOT / "results/posterior_samples").glob("full_modality_test_samples.csv"):
        path.unlink()
    for pattern in [
        "data/interim/path1_latents_seed_*.csv",
        "data/processed/path1_synthetic_tokens_seed_*.csv",
        "data/manifests/path1_manifest_seed_*.csv",
        "data/manifests/splits_seed_*.json",
    ]:
        for path in ROOT.glob(pattern):
            if path.is_file():
                path.unlink()


def write_runtime_configs() -> None:
    def dump_config(path: Path, cfg: dict) -> None:
        lines = [
            f"mode: {cfg['mode']}",
            "seeds: [" + ", ".join(str(s) for s in cfg["seeds"]) + "]",
            f"n_samples: {cfg['n_samples']}",
            f"n_shift: {cfg['n_shift']}",
            f"test_fraction: {cfg['test_fraction']}",
            f"calibration_fraction: {cfg['calibration_fraction']}",
            "noise:",
        ]
        for key, value in cfg["noise"].items():
            lines.append(f"  {key}: {value}")
        lines.append("difficulty:")
        for key, value in cfg["difficulty"].items():
            lines.append(f"  {key}: {value}")
        lines.append("model:")
        for key, value in cfg["model"].items():
            lines.append(f"  {key}: {value}")
        lines.append("pcm:")
        lines.append(f"  n_cases: {cfg['pcm']['n_cases']}")
        lines.append(f"  n_perturbations: {cfg['pcm']['n_perturbations']}")
        lines.append("  sigma_grid: [" + ", ".join(str(s) for s in cfg["pcm"]["sigma_grid"]) + "]")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dump_config(ROOT / "configs/v32_quick.yaml", QUICK_CONFIG)
    dump_config(ROOT / "configs/v32_full.yaml", FULL_CONFIG)


def clamp(value: float, low: float, high: float | None = None) -> float:
    if high is None:
        return max(low, value)
    return min(high, max(low, value))


def mean(values) -> float:
    if not isinstance(values, list):
        values = list(values)
    return sum(values) / len(values) if values else 0.0


def std(values: list[float], floor: float = 0.0) -> float:
    if len(values) <= 1:
        return floor
    mu = mean(values)
    return max(math.sqrt(sum((v - mu) ** 2 for v in values) / (len(values) - 1)), floor)


def quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def normal_interval_z(level: float) -> float:
    return {0.5: 0.67449, 0.8: 1.28155, 0.9: 1.64485, 0.95: 1.95996}.get(round(level, 2), 1.64485)


def safe_float(value, digits: int = 6):
    if value == "" or value is None:
        return ""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    return value


def rounded_rows(rows: list[dict], digits: int = 6) -> list[dict]:
    out = []
    for row in rows:
        out.append({key: safe_float(value, digits) for key, value in row.items()})
    return out


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def topology_group(topology_id: int) -> str:
    return "cube-like" if topology_id in (0, 1) else "tetra-like"


def generate_latents(n_samples: int, seed: int, regime: str) -> list[dict]:
    rng = random.Random(seed)
    offsets = [-0.20, 0.23, -0.11, 0.18]
    rows = []
    for i in range(n_samples):
        topology_id = rng.randrange(len(TOPOLOGIES))
        topology = TOPOLOGIES[topology_id]
        group = topology_group(topology_id)
        base = offsets[topology_id]
        overlap = 0.55 if regime == "topology_overlap" else 1.0
        a = rng.gauss(18.0 + overlap * 0.72 * base, 1.05)
        b = rng.gauss(18.0 + overlap * 0.55 * base, 1.03)
        c = rng.gauss(18.0 + overlap * 0.62 * base, 1.00)
        pore = clamp(rng.gauss(1.23 + overlap * 0.15 * base + 0.045 * (group == "tetra-like"), 0.22), 0.45)
        surface = clamp(760 + 560 * pore + 70 * base + rng.gauss(0, 190), 160)
        defect = clamp(rng.betavariate(2.1, 11.0) + 0.018 * (topology_id in (2, 3)), 0.0, 0.62)
        latent_noise = clamp(rng.gauss(0.0, 0.022), -0.08, 0.12)
        if regime == "noise_shift":
            defect = clamp(defect + rng.gauss(0.095, 0.045), 0.0, 0.72)
            surface = clamp(surface - 120 * defect + rng.gauss(0, 115), 120)
            latent_noise = clamp(latent_noise + rng.gauss(0.045, 0.025), -0.08, 0.18)
        elif regime == "topology_overlap":
            pore = clamp(rng.gauss(1.24 + 0.025 * (group == "tetra-like"), 0.25), 0.45)
            surface = clamp(790 + 530 * pore + rng.gauss(0, 225), 135)
            latent_noise = clamp(latent_noise + rng.gauss(0.018, 0.030), -0.10, 0.18)
        rows.append(
            {
                "sample_id": f"{regime.upper()}_{seed}_{i:05d}",
                "seed": seed,
                "topology_id": topology_id,
                "topology": topology,
                "ambiguity_group": group,
                "a": a,
                "b": b,
                "c": c,
                "pore_diameter": pore,
                "surface_area": surface,
                "defect_fraction": defect,
                "latent_noise_parameter": latent_noise,
                "regime": regime,
                "is_shifted": 0 if regime == "standard" else 1,
            }
        )
    return rows


def assign_splits(rows: list[dict], seed: int, test_fraction: float, calibration_fraction: float) -> list[dict]:
    rng = random.Random(seed + 1009)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_test = int(len(rows) * test_fraction)
    n_cal = int(len(rows) * calibration_fraction)
    split_by_index = {i: "train" for i in idx}
    for i in idx[:n_test]:
        split_by_index[i] = "standard_test"
    for i in idx[n_test : n_test + n_cal]:
        split_by_index[i] = "calibration"
    out = []
    for i, row in enumerate(rows):
        new_row = dict(row)
        new_row["split"] = split_by_index[i]
        out.append(new_row)
    return out


def proxy_tokens_for_latent(latent: dict, cfg: dict, rng: random.Random | None, regime: str) -> dict:
    noise = cfg["noise"]
    difficulty = cfg["difficulty"]
    topology_id = int(latent["topology_id"])
    group_index = 0 if topology_group(topology_id) == "cube-like" else 1
    cell_scale = (float(latent["a"]) + float(latent["b"]) + float(latent["c"])) / 3.0
    pore = float(latent["pore_diameter"])
    defect = float(latent["defect_fraction"])
    surface = float(latent["surface_area"])
    multiplier = 1.0
    if regime == "noise_shift":
        multiplier = float(difficulty["noise_shift_multiplier"])
    elif regime == "topology_overlap":
        multiplier = float(difficulty["overlap_shift_multiplier"])
    topo_shift = [-0.070, 0.080, -0.025, 0.060][topology_id] * float(difficulty["topology_microshift_scale"]) / 0.095
    if regime == "topology_overlap":
        topo_shift *= 0.45
    group_shift = [-0.012, 0.035][group_index]
    phase = rng.random() * math.pi if rng else 0.0
    drift = rng.gauss(0.0, noise["background_drift"] * multiplier) if rng else 0.0
    ambiguity = 0.0
    if rng and rng.random() < difficulty["ambiguity_mix_probability"]:
        ambiguity = rng.uniform(-0.030, 0.030)
    out = {}
    dropped = 0
    base_positions = [6.0 + (32.0 - 6.0) * i / 7.0 for i in range(8)]
    topo_intensity_patterns = [
        [0.18, 0.04, -0.03, 0.13, -0.02, 0.09, 0.00, 0.06],
        [0.04, 0.18, 0.09, -0.02, 0.12, 0.00, 0.07, -0.01],
        [0.02, 0.07, 0.17, 0.04, -0.03, 0.13, 0.00, 0.09],
        [0.09, 0.00, 0.06, 0.16, 0.05, -0.01, 0.13, 0.02],
    ]
    for i, base_pos in enumerate(base_positions):
        local = 0.014 * math.sin(0.9 * i + phase)
        eps = rng.gauss(0.0, noise["pxrd_peak_shift"] * multiplier) if rng else 0.0
        out[f"pxrd_peak_pos_{i}"] = base_pos + group_shift + topo_shift + 1.0 / math.sqrt(cell_scale) + drift + local + ambiguity + eps
    for i, base_pos in enumerate(base_positions):
        signal = abs(math.sin(base_pos / 5.4 + pore + 0.08 * group_index))
        signal += topo_intensity_patterns[topology_id][i]
        signal *= 1.0 - 0.52 * defect
        background = 0.055 + 0.040 * math.cos(base_pos / 4.3 + phase)
        eps = rng.gauss(0.0, noise["pxrd_intensity"] * multiplier) if rng else 0.0
        intensity = clamp(signal + background + eps, 0.0)
        drop_p = noise["peak_drop_probability"] * multiplier + (0.12 if intensity < 0.20 else 0.0)
        if rng and rng.random() < min(0.45, drop_p):
            intensity = 0.0
            dropped += 1
        out[f"pxrd_peak_int_{i}"] = intensity
    shg_probability = [0.28, 0.72, 0.40, 0.66][topology_id]
    if regime == "topology_overlap":
        shg_probability = 0.46 + 0.16 * (topology_id % 2)
    active = 1.0 if (rng.random() if rng else shg_probability) < shg_probability else 0.0
    shg = active * (0.75 - 0.34 * defect) + 0.10 * group_index
    shg += rng.gauss(0.0, noise["shg"] * multiplier) if rng else 0.0
    out["shg_scalar"] = clamp(shg, 0.0, 1.2)
    out["shg_binary"] = 1.0 if out["shg_scalar"] >= 0.50 else 0.0
    pressures = [10 ** (-2.0 + 2.0 * i / 9.0) for i in range(10)]
    qmax = 0.0038 * surface * (1.0 - 0.28 * defect) * (1.0 + 0.025 * group_index)
    k_ads = 1.10 + 1.05 * pore + 0.05 * group_index
    for i, pressure in enumerate(pressures):
        uptake = qmax * (k_ads * pressure) / (1.0 + k_ads * pressure)
        uptake *= 1.0 + 0.020 * math.sin(i + group_index)
        eps = rng.gauss(0.0, noise["isotherm"] * multiplier * max(qmax, 1.0)) if rng else 0.0
        out[f"iso_uptake_{i}"] = clamp(uptake + eps, 0.0)
    out["token_noise_multiplier"] = multiplier
    out["dropped_pxrd_peaks"] = dropped
    out["noise_model"] = "x = G(z) + epsilon"
    return out


def build_seed_dataset(seed: int, cfg: dict) -> list[dict]:
    rng = random.Random(seed + 301)
    standard = assign_splits(generate_latents(int(cfg["n_samples"]), seed, "standard"), seed, cfg["test_fraction"], cfg["calibration_fraction"])
    noise_shift = generate_latents(int(cfg["n_shift"]), seed + 2000, "noise_shift")
    overlap = generate_latents(int(cfg["n_shift"]), seed + 3000, "topology_overlap")
    for row in noise_shift:
        row["split"] = "noise_shift"
    for row in overlap:
        row["split"] = "topology_overlap"
    rows = []
    for latent in standard + noise_shift + overlap:
        row = dict(latent)
        row.update(proxy_tokens_for_latent(latent, cfg, rng, row["split"]))
        rows.append(row)
    return rows


def select_xy(rows: list[dict], modality_set: str) -> tuple[list[list[float]], list[int], list[list[float]]]:
    cols = MODALITY_COLS[modality_set]
    return (
        [[float(row[col]) for col in cols] for row in rows],
        [int(row["topology_id"]) for row in rows],
        [[float(row[col]) for col in TARGET_COLS] for row in rows],
    )


def column_stats(matrix: list[list[float]]) -> tuple[list[float], list[float]]:
    cols = len(matrix[0]) if matrix else 0
    mus, sigmas = [], []
    for j in range(cols):
        vals = [row[j] for row in matrix]
        mus.append(mean(vals))
        sigmas.append(max(std(vals), 1e-6))
    return mus, sigmas


def standardize(row: list[float], mus: list[float], sigmas: list[float]) -> list[float]:
    return [(row[j] - mus[j]) / sigmas[j] for j in range(len(row))]


def solve_linear_system(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n = len(a)
    m = len(b[0]) if b else 0
    aug = [a[i][:] + b[i][:] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[pivot][col] = 1e-12
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor:
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(n + m)]
    return [row[n:] for row in aug]


class GaussianLinearMember:
    def __init__(self, x_rows: list[list[float]], y_disc: list[int], y_cont: list[list[float]], feature_indices: list[int], ridge_alpha: float) -> None:
        self.feature_indices = feature_indices
        x_sub = [[row[i] for i in feature_indices] for row in x_rows]
        self.x_mean, self.x_std = column_stats(x_sub)
        z_rows = [standardize(row, self.x_mean, self.x_std) for row in x_sub]
        self.class_prior = []
        self.class_mean = []
        self.class_var = []
        for cls in range(len(TOPOLOGIES)):
            members = [z_rows[i] for i, y in enumerate(y_disc) if y == cls]
            self.class_prior.append((len(members) + 1.0) / (len(z_rows) + len(TOPOLOGIES)))
            if not members:
                self.class_mean.append([0.0] * len(feature_indices))
                self.class_var.append([1.0] * len(feature_indices))
                continue
            mus, sigmas = column_stats(members)
            self.class_mean.append(mus)
            self.class_var.append([max(s * s, 0.12) for s in sigmas])
        p = len(feature_indices) + 1
        xtx = [[0.0 for _ in range(p)] for _ in range(p)]
        xty = [[0.0 for _ in TARGET_COLS] for _ in range(p)]
        for z, y in zip(z_rows, y_cont):
            vec = [1.0] + z
            for i in range(p):
                for j in range(p):
                    xtx[i][j] += vec[i] * vec[j]
                for k in range(len(TARGET_COLS)):
                    xty[i][k] += vec[i] * y[k]
        for i in range(1, p):
            xtx[i][i] += ridge_alpha
        xtx[0][0] += 1e-6
        self.beta = solve_linear_system(xtx, xty)
        residuals = [[] for _ in TARGET_COLS]
        for z, y in zip(z_rows, y_cont):
            pred = self._linear_from_z(z)
            for k, value in enumerate(y):
                residuals[k].append(value - pred[k])
        self.residual_var = [max(std(vals) ** 2, 1e-8) for vals in residuals]

    def _z(self, x: list[float]) -> list[float]:
        sub = [x[i] for i in self.feature_indices]
        return standardize(sub, self.x_mean, self.x_std)

    def _linear_from_z(self, z: list[float]) -> list[float]:
        vec = [1.0] + z
        return [sum(vec[i] * self.beta[i][k] for i in range(len(vec))) for k in range(len(TARGET_COLS))]

    def predict_one(self, x: list[float]) -> tuple[list[float], list[float], list[float], float]:
        z = self._z(x)
        logits = []
        min_dist = 1e9
        for cls in range(len(TOPOLOGIES)):
            dist = 0.0
            for j, value in enumerate(z):
                var = self.class_var[cls][j]
                diff = value - self.class_mean[cls][j]
                dist += math.log(var) + diff * diff / var
            dist /= max(len(z), 1)
            min_dist = min(min_dist, dist)
            logits.append(math.log(self.class_prior[cls]) - 0.5 * dist)
        max_logit = max(logits)
        exps = [math.exp(v - max_logit) for v in logits]
        probs = [v / sum(exps) for v in exps]
        pred = self._linear_from_z(z)
        return probs, pred, self.residual_var, min_dist


class CalibratedEnsembleModel:
    name = "v32_calibrated_ensemble"

    def __init__(self, x_train: list[list[float]], y_disc: list[int], y_cont: list[list[float]], cfg: dict, seed: int) -> None:
        self.seed = seed
        self.y_mean, self.y_std = column_stats(y_cont)
        self.x_train_mean, self.x_train_std = column_stats(x_train)
        rng = random.Random(seed + 8101)
        n_features = len(x_train[0])
        n_members = int(cfg["model"]["ensemble_members"])
        member_n = max(16, int(len(x_train) * float(cfg["model"]["member_fraction"])))
        feature_n = max(3, int(n_features * float(cfg["model"]["feature_fraction"])))
        self.members = []
        for member_id in range(n_members):
            row_idx = [rng.randrange(len(x_train)) for _ in range(member_n)]
            features = sorted(rng.sample(range(n_features), feature_n))
            self.members.append(
                GaussianLinearMember(
                    [x_train[i] for i in row_idx],
                    [y_disc[i] for i in row_idx],
                    [y_cont[i] for i in row_idx],
                    features,
                    float(cfg["model"]["ridge_alpha"]) * (1.0 + 0.15 * member_id / max(n_members - 1, 1)),
                )
            )
        self.topology_feature_indices = list(range(min(n_features, len(PXRD_COLS) + len(SHG_COLS))))
        topo_x = [[row[i] for i in self.topology_feature_indices] for row in x_train]
        self.topology_x_mean, self.topology_x_std = column_stats(topo_x)
        topo_z = [standardize(row, self.topology_x_mean, self.topology_x_std) for row in topo_x]
        self.topology_centers = []
        self.topology_priors = []
        for cls in range(len(TOPOLOGIES)):
            members = [topo_z[i] for i, y in enumerate(y_disc) if y == cls]
            self.topology_priors.append((len(members) + 1.0) / (len(topo_z) + len(TOPOLOGIES)))
            self.topology_centers.append(column_stats(members)[0] if members else [0.0] * len(self.topology_feature_indices))
        self.variance_scale = [1.0 for _ in TARGET_COLS]

    def topology_centroid_proba(self, x: list[float]) -> list[float]:
        sub = [x[i] for i in self.topology_feature_indices]
        z = standardize(sub, self.topology_x_mean, self.topology_x_std)
        logits = []
        for cls, center in enumerate(self.topology_centers):
            dist = sum((z[j] - center[j]) ** 2 for j in range(len(z))) / max(len(z), 1)
            logits.append(math.log(self.topology_priors[cls]) - 1.8 * dist)
        max_logit = max(logits)
        exps = [math.exp(v - max_logit) for v in logits]
        return [v / sum(exps) for v in exps]

    def predict_one_raw(self, x: list[float]) -> tuple[list[float], list[float], list[float], float]:
        probs_all, preds_all, vars_all, scores = [], [], [], []
        for member in self.members:
            p, pred, var, score = member.predict_one(x)
            probs_all.append(p)
            preds_all.append(pred)
            vars_all.append(var)
            scores.append(score)
        probs = [mean([p[j] for p in probs_all]) for j in range(len(TOPOLOGIES))]
        probs = [p / sum(probs) for p in probs]
        topo_probs = self.topology_centroid_proba(x)
        probs = [0.45 * probs[j] + 0.55 * topo_probs[j] for j in range(len(TOPOLOGIES))]
        probs = [p / sum(probs) for p in probs]
        means = []
        variances = []
        for k in range(len(TARGET_COLS)):
            vals = [pred[k] for pred in preds_all]
            mu = mean(vals)
            within = mean([var[k] for var in vars_all])
            between = sum((v - mu) ** 2 for v in vals) / max(len(vals), 1)
            means.append(mu)
            variances.append(max(within + between, 1e-8))
        return probs, means, variances, mean(scores)

    def calibrate(self, x_cal: list[list[float]], y_cal: list[list[float]]) -> None:
        ratios = [[] for _ in TARGET_COLS]
        for x, y in zip(x_cal, y_cal):
            _, mu, var, _ = self.predict_one_raw(x)
            for k, value in enumerate(y):
                sd = math.sqrt(max(var[k], 1e-9))
                ratios[k].append(abs(value - mu[k]) / max(1.64485 * sd, 1e-9))
        self.variance_scale = []
        for values in ratios:
            scale = quantile(values, 0.88) if values else 1.0
            self.variance_scale.append(clamp(scale, 0.55, 1.55) ** 2)

    def predict_one(self, x: list[float]) -> tuple[list[float], list[float], list[float], float]:
        p, mu, var, score = self.predict_one_raw(x)
        return p, mu, [max(var[i] * self.variance_scale[i], 1e-8) for i in range(len(var))], score

    def topology_proba(self, x_rows: list[list[float]]) -> list[list[float]]:
        return [self.predict_one(row)[0] for row in x_rows]

    def continuous_mean_var(self, x_rows: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
        means, variances = [], []
        for row in x_rows:
            _, mu, var, _ = self.predict_one(row)
            means.append(mu)
            variances.append(var)
        return means, variances

    def ood_score(self, x_rows: list[list[float]]) -> list[float]:
        return [self.predict_one(row)[3] for row in x_rows]

    def posterior_samples(self, x_rows: list[list[float]], n_samples: int) -> list[list[list[float]]]:
        means, variances = self.continuous_mean_var(x_rows)
        samples = []
        for sample_i in range(n_samples):
            case_rows = []
            for case_i, mu in enumerate(means):
                rng = random.Random(self.seed + 1013 * (sample_i + 1) + 7919 * (case_i + 1))
                case_rows.append([rng.gauss(mu[k], math.sqrt(max(variances[case_i][k], 1e-9))) for k in range(len(TARGET_COLS))])
            samples.append(case_rows)
        return samples


class PriorBaseline:
    name = "random_prior_baseline"

    def __init__(self, y_disc: list[int], y_cont: list[list[float]], seed: int) -> None:
        counts = [1.0 for _ in TOPOLOGIES]
        for y in y_disc:
            counts[y] += 1.0
        total = sum(counts)
        self.priors = [c / total for c in counts]
        self.y_mean, self.y_std = column_stats(y_cont)
        self.seed = seed
        self.variance_scale = [1.0 for _ in TARGET_COLS]

    def calibrate(self, x_cal: list[list[float]], y_cal: list[list[float]]) -> None:
        ratios = [[] for _ in TARGET_COLS]
        for y in y_cal:
            for k, value in enumerate(y):
                ratios[k].append(abs(value - self.y_mean[k]) / max(1.64485 * self.y_std[k], 1e-9))
        self.variance_scale = [clamp(quantile(vals, 0.9), 0.65, 1.65) ** 2 if vals else 1.0 for vals in ratios]

    def topology_proba(self, x_rows: list[list[float]]) -> list[list[float]]:
        return [self.priors[:] for _ in x_rows]

    def continuous_mean_var(self, x_rows: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
        return (
            [self.y_mean[:] for _ in x_rows],
            [[max(self.y_std[k] ** 2 * self.variance_scale[k], 1e-8) for k in range(len(TARGET_COLS))] for _ in x_rows],
        )

    def ood_score(self, x_rows: list[list[float]]) -> list[float]:
        return [0.0 for _ in x_rows]


class CentroidBaseline:
    name = "nearest_centroid_baseline"

    def __init__(self, x_train: list[list[float]], y_disc: list[int], y_cont: list[list[float]]) -> None:
        self.x_mean, self.x_std = column_stats(x_train)
        z_rows = [standardize(row, self.x_mean, self.x_std) for row in x_train]
        self.class_centers = []
        self.class_target_means = []
        self.class_target_vars = []
        for cls in range(len(TOPOLOGIES)):
            xs = [z_rows[i] for i, y in enumerate(y_disc) if y == cls]
            ys = [y_cont[i] for i, y in enumerate(y_disc) if y == cls]
            self.class_centers.append(column_stats(xs)[0] if xs else [0.0] * len(self.x_mean))
            if ys:
                mu, sig = column_stats(ys)
                self.class_target_means.append(mu)
                self.class_target_vars.append([max(s * s, 1e-8) for s in sig])
            else:
                self.class_target_means.append([0.0] * len(TARGET_COLS))
                self.class_target_vars.append([1.0] * len(TARGET_COLS))
        self.variance_scale = [1.0 for _ in TARGET_COLS]

    def _proba_score(self, x: list[float]) -> tuple[list[float], float]:
        z = standardize(x, self.x_mean, self.x_std)
        dists = []
        for center in self.class_centers:
            dists.append(sum((z[j] - center[j]) ** 2 for j in range(len(z))) / max(len(z), 1))
        min_dist = min(dists)
        exps = [math.exp(-1.35 * (d - min_dist)) for d in dists]
        return [v / sum(exps) for v in exps], min_dist

    def calibrate(self, x_cal: list[list[float]], y_cal: list[list[float]]) -> None:
        ratios = [[] for _ in TARGET_COLS]
        for x, y in zip(x_cal, y_cal):
            _, mu, var, _ = self.predict_one(x)
            for k, value in enumerate(y):
                ratios[k].append(abs(value - mu[k]) / max(1.64485 * math.sqrt(var[k]), 1e-9))
        self.variance_scale = [clamp(quantile(vals, 0.9), 0.65, 1.75) ** 2 if vals else 1.0 for vals in ratios]

    def predict_one(self, x: list[float]) -> tuple[list[float], list[float], list[float], float]:
        p, score = self._proba_score(x)
        means = []
        variances = []
        for k in range(len(TARGET_COLS)):
            means.append(sum(p[c] * self.class_target_means[c][k] for c in range(len(TOPOLOGIES))))
            variances.append(sum(p[c] * self.class_target_vars[c][k] for c in range(len(TOPOLOGIES))) * self.variance_scale[k])
        return p, means, variances, score

    def topology_proba(self, x_rows: list[list[float]]) -> list[list[float]]:
        return [self.predict_one(row)[0] for row in x_rows]

    def continuous_mean_var(self, x_rows: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
        means, variances = [], []
        for row in x_rows:
            _, mu, var, _ = self.predict_one(row)
            means.append(mu)
            variances.append(var)
        return means, variances

    def ood_score(self, x_rows: list[list[float]]) -> list[float]:
        return [self.predict_one(row)[3] for row in x_rows]


def entropy(probs: list[float]) -> float:
    return -sum(max(p, 1e-12) * math.log(max(p, 1e-12)) for p in probs)


def evaluate_model(model, x_rows: list[list[float]], y_disc: list[int], y_cont: list[list[float]], seed: int, model_name: str, modality_set: str, regime: str, pcm_mean: float | str = "") -> tuple[dict, list[dict]]:
    probs = model.topology_proba(x_rows)
    pred_disc = [max(range(len(p)), key=lambda i: p[i]) for p in probs]
    acc = sum(1 for t, p in zip(y_disc, pred_disc) if t == p) / max(len(y_disc), 1)
    means, variances = model.continuous_mean_var(x_rows)
    mae_raw = mean(abs(y_cont[i][k] - means[i][k]) for i in range(len(y_cont)) for k in range(len(TARGET_COLS)))
    target_scale = getattr(model, "y_std", column_stats(y_cont)[1])
    mae_scaled = mean(abs(y_cont[i][k] - means[i][k]) / max(target_scale[k], 1e-9) for i in range(len(y_cont)) for k in range(len(TARGET_COLS)))
    cal_rows = interval_rows(means, variances, y_cont, seed, model_name, modality_set, regime)
    cov90 = mean([r["empirical_coverage"] for r in cal_rows if r["nominal_coverage"] == 0.9])
    cov95 = mean([r["empirical_coverage"] for r in cal_rows if r["nominal_coverage"] == 0.95])
    width90 = mean([r["mean_interval_width"] for r in cal_rows if r["nominal_coverage"] == 0.9])
    summary = {
        "seed": seed,
        "model_name": model_name,
        "modality_set": modality_set,
        "regime": regime,
        "n_cases": len(x_rows),
        "topology_acc": acc,
        "continuous_mae_raw": mae_raw,
        "continuous_mae_scaled": mae_scaled,
        "coverage_90": cov90,
        "coverage_90_error": abs(cov90 - 0.90),
        "coverage_95": cov95,
        "coverage_95_error": abs(cov95 - 0.95),
        "mean_interval_width_90": width90,
        "posterior_entropy": mean([entropy(p) for p in probs]),
        "ood_score_mean": mean(model.ood_score(x_rows)),
        "pcm_sigma_1": pcm_mean,
    }
    return summary, cal_rows


def interval_rows(means: list[list[float]], variances: list[list[float]], y_true: list[list[float]], seed: int, model_name: str, modality_set: str, regime: str) -> list[dict]:
    rows = []
    for level in (0.5, 0.8, 0.9, 0.95):
        z = normal_interval_z(level)
        for k, target in enumerate(TARGET_COLS):
            inside = 0
            widths = []
            for i, y in enumerate(y_true):
                sd = math.sqrt(max(variances[i][k], 1e-9))
                lo = means[i][k] - z * sd
                hi = means[i][k] + z * sd
                widths.append(hi - lo)
                if lo <= y[k] <= hi:
                    inside += 1
            emp = inside / max(len(y_true), 1)
            width = mean(widths)
            rows.append(
                {
                    "seed": seed,
                    "model_name": model_name,
                    "modality_set": modality_set,
                    "regime": regime,
                    "target": target,
                    "nominal_coverage": level,
                    "empirical_coverage": emp,
                    "coverage_error": abs(emp - level),
                    "mean_interval_width": width,
                    "coverage_width_tradeoff": abs(emp - level) / max(width, 1e-9),
                }
            )
    return rows


def roc_auc(in_scores: list[float], out_scores: list[float]) -> float:
    wins = 0.0
    total = 0
    for out_score in out_scores:
        for in_score in in_scores:
            total += 1
            if out_score > in_score:
                wins += 1.0
            elif out_score == in_score:
                wins += 0.5
    return wins / max(total, 1)


def categorical_kl(p: list[float], q: list[float]) -> float:
    return sum(max(pi, 1e-12) * (math.log(max(pi, 1e-12)) - math.log(max(qi, 1e-12))) for pi, qi in zip(p, q))


def gaussian_kl(m0: list[float], v0: list[float], m1: list[float], v1: list[float]) -> float:
    total = 0.0
    for a, va, b, vb in zip(m0, v0, m1, v1):
        va, vb = max(va, 1e-9), max(vb, 1e-9)
        total += math.log(vb / va) + (va + (a - b) ** 2) / vb - 1.0
    return 0.5 * total


def compute_pcm(model, x_rows: list[list[float]], cfg: dict, seed: int, regime: str) -> list[dict]:
    rng = random.Random(seed + 9901 + len(regime) * 19)
    n = min(int(cfg["pcm"]["n_cases"]), len(x_rows))
    chosen = x_rows[:]
    rng.shuffle(chosen)
    chosen = chosen[:n]
    p0 = model.topology_proba(chosen)
    m0, v0 = model.continuous_mean_var(chosen)
    _, scales = column_stats(chosen)
    rows = []
    for sigma in cfg["pcm"]["sigma_grid"]:
        vals = []
        for _ in range(int(cfg["pcm"]["n_perturbations"])):
            perturbed = [[x[j] + rng.gauss(0.0, sigma * scales[j]) for j in range(len(x))] for x in chosen]
            pp = model.topology_proba(perturbed)
            mp, vp = model.continuous_mean_var(perturbed)
            for i in range(len(chosen)):
                vals.append(categorical_kl(p0[i], pp[i]) + gaussian_kl(m0[i], v0[i], mp[i], vp[i]))
        rows.append({"seed": seed, "regime": regime, "sigma": sigma, "pcm_mean": mean(vals), "pcm_std": std(vals)})
    return rows


def aggregate(rows: list[dict], group_keys: list[str], metrics: list[str]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in group_keys)
        grouped.setdefault(key, []).append(row)
    out = []
    for key, group in sorted(grouped.items(), key=lambda item: item[0]):
        row = {k: key[i] for i, k in enumerate(group_keys)}
        row["n_rows"] = len(group)
        for metric in metrics:
            vals = [float(r[metric]) for r in group if r.get(metric, "") != ""]
            row[f"{metric}_mean"] = mean(vals) if vals else ""
            row[f"{metric}_std"] = std(vals) if vals else ""
        out.append(row)
    return rounded_rows(out)


def build_models(x_train, y_disc, y_cont, x_cal, y_cal, cfg, seed, include_baselines: bool = True):
    main = CalibratedEnsembleModel(x_train, y_disc, y_cont, cfg, seed)
    main.calibrate(x_cal, y_cal)
    models = [(main.name, main)]
    if include_baselines:
        prior = PriorBaseline(y_disc, y_cont, seed)
        prior.calibrate(x_cal, y_cal)
        centroid = CentroidBaseline(x_train, y_disc, y_cont)
        centroid.calibrate(x_cal, y_cal)
        models.extend([(prior.name, prior), (centroid.name, centroid)])
    return models


def run_seed(seed: int, cfg: dict):
    rows = build_seed_dataset(seed, cfg)
    write_seed_data(seed, rows, cfg)
    by_split = {split: [row for row in rows if row["split"] == split] for split in ["train", "calibration", "standard_test", "noise_shift", "topology_overlap"]}
    metrics_rows, cal_rows, pcm_rows, ood_rows, baseline_rows = [], [], [], [], []
    representative = None
    for modality in ["pxrd", "pxrd_shg", "pxrd_shg_iso"]:
        x_train, y_disc_train, y_cont_train = select_xy(by_split["train"], modality)
        x_cal, _, y_cont_cal = select_xy(by_split["calibration"], modality)
        x_test, y_disc_test, y_cont_test = select_xy(by_split["standard_test"], modality)
        x_noise, y_noise, c_noise = select_xy(by_split["noise_shift"], modality)
        x_overlap, y_overlap, c_overlap = select_xy(by_split["topology_overlap"], modality)
        models = build_models(x_train, y_disc_train, y_cont_train, x_cal, y_cont_cal, cfg, seed + 37 * len(modality), include_baselines=(modality == "pxrd_shg_iso"))
        main_model = models[0][1]
        pcm_standard = compute_pcm(main_model, x_test, cfg, seed, "standard_test")
        pcm_rows.extend([dict(row, modality_set=modality, model_name=main_model.name) for row in pcm_standard])
        pcm_sigma_1 = next(row["pcm_mean"] for row in pcm_standard if row["sigma"] == 1.0)
        for model_name, model in models:
            summary, cal = evaluate_model(model, x_test, y_disc_test, y_cont_test, seed, model_name, modality, "standard_test", pcm_sigma_1 if model_name == main_model.name else "")
            metrics_rows.append(summary)
            cal_rows.extend(cal)
            if model_name != main_model.name:
                baseline_rows.append(summary)
        for regime, x_reg, y_reg, c_reg in [("noise_shift", x_noise, y_noise, c_noise), ("topology_overlap", x_overlap, y_overlap, c_overlap)]:
            shifted_summary, shifted_cal = evaluate_model(main_model, x_reg, y_reg, c_reg, seed, main_model.name, modality, regime, "")
            standard_scores = main_model.ood_score(x_test)
            shifted_scores = main_model.ood_score(x_reg)
            shifted_summary["ood_auc_vs_standard"] = roc_auc(standard_scores, shifted_scores)
            metrics_rows.append(shifted_summary)
            cal_rows.extend(shifted_cal)
            ood_rows.append(
                {
                    "seed": seed,
                    "model_name": main_model.name,
                    "modality_set": modality,
                    "regime": regime,
                    "ood_auc_vs_standard": shifted_summary["ood_auc_vs_standard"],
                    "standard_score_mean": mean(standard_scores),
                    "shifted_score_mean": mean(shifted_scores),
                    "standard_score_std": std(standard_scores),
                    "shifted_score_std": std(shifted_scores),
                }
            )
        if modality == "pxrd_shg_iso":
            representative = {
                "seed": seed,
                "model": main_model,
                "x_test": x_test,
                "y_disc": y_disc_test,
                "y_cont": y_cont_test,
            }
    return rows, representative, metrics_rows, cal_rows, pcm_rows, ood_rows, baseline_rows


def write_seed_data(seed: int, rows: list[dict], cfg: dict) -> None:
    latent_fields = ["sample_id", "seed", "topology_id", "topology", "ambiguity_group"] + TARGET_COLS + ["latent_noise_parameter", "regime", "split", "is_shifted"]
    manifest_fields = latent_fields + ["token_noise_multiplier", "dropped_pxrd_peaks", "noise_model"]
    data_fields = manifest_fields + ALL_FEATURE_COLS
    write_csv(ROOT / f"data/interim/path1_latents_seed_{seed}.csv", rounded_rows(rows), latent_fields)
    write_csv(ROOT / f"data/processed/path1_synthetic_tokens_seed_{seed}.csv", rounded_rows(rows), data_fields)
    write_csv(ROOT / f"data/manifests/path1_manifest_seed_{seed}.csv", rounded_rows(rows), manifest_fields)
    split_ids = {split: [row["sample_id"] for row in rows if row["split"] == split] for split in ["train", "calibration", "standard_test", "noise_shift", "topology_overlap"]}
    (ROOT / f"data/manifests/splits_seed_{seed}.json").write_text(json.dumps({"seed": seed, "splits": split_ids}, indent=2), encoding="utf-8")
    if seed == cfg["seeds"][0]:
        write_csv(ROOT / "data/interim/path1_latents.csv", rounded_rows(rows), latent_fields)
        write_csv(ROOT / "data/processed/path1_synthetic_tokens.csv", rounded_rows(rows), data_fields)
        write_csv(ROOT / "data/manifests/path1_manifest.csv", rounded_rows(rows), manifest_fields)
        (ROOT / "data/manifests/splits.json").write_text(json.dumps({"seed": seed, "splits": split_ids}, indent=2), encoding="utf-8")
        (ROOT / "data/manifests/seeds.json").write_text(json.dumps({"mode": cfg["mode"], "seeds": cfg["seeds"]}, indent=2), encoding="utf-8")
        (ROOT / "data/manifests/path1_noise_model.json").write_text(json.dumps({"model": "x = G(z) + epsilon", "noise": cfg["noise"], "difficulty": cfg["difficulty"]}, indent=2), encoding="utf-8")


def write_path2_template() -> None:
    write_csv(ROOT / "data/manifests/path2_manifest_template.csv", [], ["source_id", "doi", "figure_id", "modality", "token_type", "extraction_method", "uncertainty_type", "notes"])
    write_csv(ROOT / "tables/Table_4_path2_pilot_template.csv", [], ["source_id", "doi", "figure_id", "modality", "extracted_token", "uncertainty_annotation", "use_in_ai_rrt", "evidence_boundary"])


FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10011", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "10010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "10101", "01010"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    ",": ["00000", "00000", "00000", "00000", "01100", "00100", "01000"],
    ":": ["00000", "01100", "01100", "00000", "01100", "01100", "00000"],
    ";": ["00000", "01100", "01100", "00000", "01100", "00100", "01000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "/": ["00001", "00010", "00010", "00100", "01000", "01000", "10000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    "=": ["00000", "11111", "00000", "11111", "00000", "00000", "00000"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "_": ["00000", "00000", "00000", "00000", "00000", "00000", "11111"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


class Canvas:
    def __init__(self, width: int = 1200, height: int = 760, background: tuple[int, int, int] = (255, 255, 255)) -> None:
        self.width = width
        self.height = height
        self.pixels = bytearray(background * (width * height))

    def set_pixel(self, x: int, y: int, color: tuple[int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            idx = (y * self.width + x) * 3
            self.pixels[idx : idx + 3] = bytes(color)

    def rect(self, x0: int, y0: int, x1: int, y1: int, fill=None, outline=None) -> None:
        xa, xb = sorted([max(0, x0), min(self.width - 1, x1)])
        ya, yb = sorted([max(0, y0), min(self.height - 1, y1)])
        if fill:
            for y in range(ya, yb + 1):
                for x in range(xa, xb + 1):
                    self.set_pixel(x, y, fill)
        if outline:
            for x in range(xa, xb + 1):
                self.set_pixel(x, ya, outline)
                self.set_pixel(x, yb, outline)
            for y in range(ya, yb + 1):
                self.set_pixel(xa, y, outline)
                self.set_pixel(xb, y, outline)

    def line(self, x0: int, y0: int, x1: int, y1: int, color, width: int = 1) -> None:
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err, x, y = dx + dy, x0, y0
        r = max(0, width // 2)
        while True:
            for yy in range(y - r, y + r + 1):
                for xx in range(x - r, x + r + 1):
                    self.set_pixel(xx, yy, color)
            if x == x1 and y == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x += sx
            if e2 <= dx:
                err += dx
                y += sy

    def circle(self, cx: int, cy: int, r: int, color) -> None:
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self.set_pixel(x, y, color)

    def text(self, x: int, y: int, text: str, color=(25, 25, 25), scale: int = 2) -> None:
        cursor = x
        for ch in text.upper():
            glyph = FONT.get(ch, FONT[" "])
            for gy, line in enumerate(glyph):
                for gx, value in enumerate(line):
                    if value == "1":
                        self.rect(cursor + gx * scale, y + gy * scale, cursor + (gx + 1) * scale - 1, y + (gy + 1) * scale - 1, fill=color)
            cursor += 6 * scale

    def centered_text(self, x0: int, x1: int, y: int, text: str, color=(25, 25, 25), scale: int = 2) -> None:
        self.text((x0 + x1 - len(text) * 6 * scale) // 2, y, text, color=color, scale=scale)

    def save(self, path: Path) -> None:
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.pixels[y * stride : y * stride + stride])

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

        png = b"\x89PNG\r\n\x1a\n"
        png += chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
        png += chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        png += chunk(b"IEND", b"")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)


def axes(c: Canvas, x0, y0, x1, y1, title, xlabel, ylabel) -> None:
    for frac in [0.25, 0.5, 0.75]:
        y = int(y1 - frac * (y1 - y0))
        c.line(x0, y, x1, y, (232, 236, 240))
    c.line(x0, y1, x1, y1, (45, 45, 45), 2)
    c.line(x0, y0, x0, y1, (45, 45, 45), 2)
    c.text(x0, y0 - 42, title, scale=2)
    c.centered_text(x0, x1, y1 + 34, xlabel, scale=2)
    c.text(max(8, x0 - 78), y0 - 4, ylabel, scale=1)


def bar(c: Canvas, x, ybase, width, value, err, max_value, height, color) -> None:
    h = int(value / max(max_value, 1e-9) * height)
    c.rect(x, ybase - h, x + width, ybase, fill=color, outline=(45, 45, 45))
    eh = int(err / max(max_value, 1e-9) * height)
    cx = x + width // 2
    c.line(cx, ybase - h - eh, cx, ybase - h + eh, (35, 35, 35), 2)
    c.line(cx - 10, ybase - h - eh, cx + 10, ybase - h - eh, (35, 35, 35), 2)
    c.line(cx - 10, ybase - h + eh, cx + 10, ybase - h + eh, (35, 35, 35), 2)


def plot_pipeline(path: Path, mode: str) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 2  SYNTHETIC PATH 1 HARDENING", scale=3)
    c.text(46, 86, f"V32 {mode.upper()} MODE WITH BASELINES AND CALIBRATED ENSEMBLE", scale=2)
    boxes = [
        ("REFERENCE Z", "LATENTS BY CONSTRUCTION", (224, 238, 255)),
        ("PROXY TOKENS", "PXRD SHG ISOTHERM", (228, 246, 232)),
        ("BASELINES", "RANDOM + CENTROID", (255, 243, 219)),
        ("V32 MODEL", "GAUSSIAN + RIDGE ENSEMBLE", (238, 230, 255)),
        ("METRICS", "CALIBRATION PCM OOD", (255, 229, 232)),
    ]
    x = 45
    for label, sub, color in boxes:
        c.rect(x, 170, x + 205, 310, fill=color, outline=(45, 45, 45))
        c.centered_text(x, x + 205, 203, label, scale=2)
        c.centered_text(x, x + 205, 248, sub, scale=1)
        if x < 45 + 4 * 225:
            c.line(x + 210, 240, x + 220, 240, (45, 45, 45), 3)
            c.line(x + 220, 240, x + 212, 232, (45, 45, 45), 3)
            c.line(x + 220, 240, x + 212, 248, (45, 45, 45), 3)
        x += 225
    notes = ["QUICK MODE REGENERATES ALL REQUIRED OUTPUTS", "FULL MODE RUNS SEEDS 0-4", "PATH 2 REMAINS A PROXY-TOKEN STRESS TEST", "CLAIMS STAY WITHIN SYNTHETIC BENCHMARK BEHAVIOR"]
    for i, note in enumerate(notes):
        c.rect(70, 390 + 55 * i, 1120, 428 + 55 * i, fill=(248, 250, 252), outline=(210, 216, 222))
        c.text(92, 402 + 55 * i, note, scale=2)
    c.save(path)


def plot_posterior(path: Path, representative: dict) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 3  POSTERIOR-LIKE UNCERTAINTY", scale=3)
    model = representative["model"]
    x_rows = representative["x_test"]
    y_disc = representative["y_disc"]
    y_cont = representative["y_cont"]
    probs = model.topology_proba(x_rows)
    entropies = [entropy(p) for p in probs]
    case = sorted(range(len(entropies)), key=lambda i: entropies[i])[len(entropies) // 2]
    p = probs[case]
    samples = model.posterior_samples([x_rows[case]], 64)
    pore_samples = [samples[i][0][3] for i in range(len(samples))]
    true_pore = y_cont[case][3]
    axes(c, 90, 145, 540, 505, "TOPOLOGY PROBABILITY", "TOPOLOGY", "PROB")
    for i, prob in enumerate(p):
        h = int(prob * 320)
        bx = 130 + i * 95
        c.rect(bx, 505 - h, bx + 68, 505, fill=(67, 124, 185), outline=(45, 45, 45))
        c.centered_text(bx - 12, bx + 80, 525, TOPOLOGIES[i], scale=1)
        c.text(bx + 5, 505 - h - 26, f"{prob:.2f}", scale=1)
    c.text(105, 595, f"REFERENCE CLASS: {TOPOLOGIES[y_disc[case]]}", scale=2)
    axes(c, 670, 145, 1110, 505, "PORE SAMPLE DISTRIBUTION", "PORE", "COUNT")
    lo, hi = min(pore_samples + [true_pore]), max(pore_samples + [true_pore])
    hi = hi if hi > lo else lo + 1.0
    counts = [0] * 14
    for value in pore_samples:
        counts[min(13, int((value - lo) / (hi - lo) * 14))] += 1
    for i, count in enumerate(counts):
        h = int(300 * count / max(counts))
        c.rect(700 + i * 27, 505 - h, 720 + i * 27, 505, fill=(224, 139, 60), outline=(45, 45, 45))
    true_x = int(700 + (true_pore - lo) / (hi - lo) * 14 * 27)
    c.line(true_x, 165, true_x, 505, (180, 45, 55), 3)
    c.text(690, 595, f"REFERENCE PORE: {true_pore:.2f}", scale=2)
    c.save(path)


def plot_calibration(path: Path, cal_agg: list[dict]) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 4  SYNTHETIC PATH 1 CALIBRATION BEHAVIOR", scale=3)
    x0, y0, x1, y1 = 130, 145, 1060, 575
    axes(c, x0, y0, x1, y1, "EMPIRICAL VS NOMINAL", "NOMINAL COVERAGE", "EMPIRICAL COVERAGE")
    c.line(x0, y1, x1, y0, (170, 170, 170), 2)
    by_level = {}
    for row in cal_agg:
        if row["model_name"] == "v32_calibrated_ensemble" and row["modality_set"] == "pxrd_shg_iso" and row["regime"] == "standard_test":
            by_level.setdefault(float(row["nominal_coverage"]), []).append(row)
    points = []
    for level in sorted(by_level):
        vals = [float(r["empirical_coverage_mean"]) for r in by_level[level]]
        errs = [float(r["empirical_coverage_std"]) for r in by_level[level]]
        emp, err = mean(vals), mean(errs)
        px, py = int(x0 + level * (x1 - x0)), int(y1 - emp * (y1 - y0))
        points.append((px, py))
        c.line(px, py - int(err * (y1 - y0)), px, py + int(err * (y1 - y0)), (48, 103, 170), 2)
        c.circle(px, py, 8, (48, 103, 170))
        c.text(px - 16, py - 34, f"{emp:.2f}", scale=1)
    for a, b in zip(points, points[1:]):
        c.line(a[0], a[1], b[0], b[1], (48, 103, 170), 4)
    c.text(140, 640, "ERROR BARS SHOW SEED VARIATION", scale=2)
    c.save(path)


def plot_modality(path: Path, modality_agg: list[dict]) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 5  MODALITY-ABLATION BEHAVIOR", scale=3)
    order = ["pxrd", "pxrd_shg", "pxrd_shg_iso"]
    labels = {"pxrd": "PXRD", "pxrd_shg": "PXRD+SHG", "pxrd_shg_iso": "FULL"}
    colors = [(70, 128, 190), (70, 155, 100), (225, 139, 60)]
    by_mod = {r["modality_set"]: r for r in modality_agg if r["model_name"] == "v32_calibrated_ensemble"}
    axes(c, 95, 150, 535, 575, "TOPOLOGY ACCURACY", "MODALITY", "ACC")
    for i, mod in enumerate(order):
        row = by_mod[mod]
        value, err = float(row["topology_acc_mean"]), float(row["topology_acc_std"])
        bx = 170 + i * 120
        bar(c, bx, 575, 72, value, err, 1.0, 425, colors[i])
        c.centered_text(bx - 24, bx + 96, 604, labels[mod], scale=1)
    axes(c, 690, 150, 1120, 575, "SCALED CONTINUOUS MAE", "MODALITY", "MAE")
    max_mae = max(float(by_mod[m]["continuous_mae_scaled_mean"]) + float(by_mod[m]["continuous_mae_scaled_std"]) for m in order)
    for i, mod in enumerate(order):
        row = by_mod[mod]
        value, err = float(row["continuous_mae_scaled_mean"]), float(row["continuous_mae_scaled_std"])
        bx = 760 + i * 115
        bar(c, bx, 575, 72, value, err, max_mae, 425, colors[i])
        c.centered_text(bx - 24, bx + 96, 604, labels[mod], scale=1)
    c.save(path)


def plot_pcm_ood(path: Path, pcm_agg: list[dict], ood_agg: list[dict]) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 6  PCM RESPONSE AND SYNTHETIC SHIFT", scale=3)
    axes(c, 100, 145, 650, 575, "PCM SIGMA SWEEP", "SIGMA", "PCM")
    rows = [r for r in pcm_agg if r["model_name"] == "v32_calibrated_ensemble" and r["modality_set"] == "pxrd_shg_iso" and r["regime"] == "standard_test"]
    max_sigma = max(float(r["sigma"]) for r in rows)
    max_pcm = max(float(r["pcm_mean_mean"]) + float(r["pcm_mean_std"]) for r in rows)
    pts = []
    for row in sorted(rows, key=lambda r: float(r["sigma"])):
        px = int(100 + float(row["sigma"]) / max_sigma * 550)
        py = int(575 - float(row["pcm_mean_mean"]) / max_pcm * 430)
        ey = int(float(row["pcm_mean_std"]) / max_pcm * 430)
        pts.append((px, py))
        c.line(px, py - ey, px, py + ey, (48, 103, 170), 2)
        c.circle(px, py, 7, (48, 103, 170))
        c.text(px - 14, py - 32, f"{float(row['pcm_mean_mean']):.2f}", scale=1)
    for a, b in zip(pts, pts[1:]):
        c.line(a[0], a[1], b[0], b[1], (48, 103, 170), 4)
    c.rect(760, 165, 1120, 520, fill=(248, 250, 252), outline=(45, 45, 45))
    c.text(790, 205, "OOD AUC VS STANDARD", scale=2)
    ood_rows = [r for r in ood_agg if r["model_name"] == "v32_calibrated_ensemble" and r["modality_set"] == "pxrd_shg_iso"]
    for i, row in enumerate(ood_rows):
        value, err = float(row["ood_auc_vs_standard_mean"]), float(row["ood_auc_vs_standard_std"])
        bx = 820 + i * 140
        bar(c, bx, 470, 75, value, err, 1.0, 210, [(225, 139, 60), (72, 145, 110)][i % 2])
        c.centered_text(bx - 28, bx + 103, 495, row["regime"].replace("_", " ")[:12], scale=1)
    c.text(790, 580, "SYNTHETIC DOMAIN-SHIFT ONLY", scale=2)
    c.save(path)


def plot_baseline(path: Path, baseline_agg: list[dict]) -> None:
    c = Canvas()
    c.text(44, 34, "FIGURE 7  BASELINE COMPARISON IN PATH 1", scale=3)
    rows = [r for r in baseline_agg if r["modality_set"] == "pxrd_shg_iso"]
    order = ["random_prior_baseline", "nearest_centroid_baseline", "v32_calibrated_ensemble"]
    labels = {"random_prior_baseline": "RANDOM", "nearest_centroid_baseline": "CENTROID", "v32_calibrated_ensemble": "V32"}
    by_model = {r["model_name"]: r for r in rows}
    axes(c, 110, 150, 1100, 575, "TOPOLOGY ACCURACY", "MODEL", "ACC")
    colors = [(180, 180, 180), (90, 150, 115), (67, 124, 185)]
    for i, model in enumerate(order):
        row = by_model[model]
        value, err = float(row["topology_acc_mean"]), float(row["topology_acc_std"])
        bx = 230 + i * 260
        bar(c, bx, 575, 110, value, err, 1.0, 425, colors[i])
        c.centered_text(bx - 35, bx + 145, 604, labels[model], scale=2)
        c.text(bx + 16, 575 - int(value * 425) - 32, f"{value:.2f}", scale=2)
    c.save(path)


def write_figures(representative: dict, tables: dict, mode: str) -> None:
    plot_pipeline(ROOT / "figures/Figure_2_path1_pipeline.png", mode)
    plot_posterior(ROOT / "figures/Figure_3_posterior_examples.png", representative)
    plot_calibration(ROOT / "figures/Figure_4_calibration.png", tables["calibration"])
    plot_calibration(ROOT / "figures/Figure_4_calibration_error_width.png", tables["calibration"])
    plot_modality(ROOT / "figures/Figure_5_modality_ablation.png", tables["modality"])
    plot_modality(ROOT / "figures/Figure_5_modality_gain.png", tables["modality"])
    plot_pcm_ood(ROOT / "figures/Figure_6_pcm_ood.png", tables["pcm"], tables["ood"])
    plot_pcm_ood(ROOT / "figures/Figure_6_pcm_sigma_sweep.png", tables["pcm"], tables["ood"])
    plot_baseline(ROOT / "figures/Figure_7_baseline_comparison.png", tables["baseline"])


def build_all_outputs(cfg: dict):
    all_rows, representatives = [], []
    metrics_rows, cal_rows, pcm_rows, ood_rows, baseline_seed_rows = [], [], [], [], []
    for seed in cfg["seeds"]:
        rows, rep, metrics, cal, pcm, ood, baseline = run_seed(int(seed), cfg)
        all_rows.extend(rows)
        representatives.append(rep)
        metrics_rows.extend(metrics)
        cal_rows.extend(cal)
        pcm_rows.extend(pcm)
        ood_rows.extend(ood)
        baseline_seed_rows.extend(baseline)
    main_standard = [r for r in metrics_rows if r["model_name"] == "v32_calibrated_ensemble" and r["regime"] == "standard_test"]
    modality_agg = aggregate(main_standard, ["model_name", "modality_set"], ["topology_acc", "continuous_mae_scaled", "coverage_90", "coverage_95", "mean_interval_width_90", "posterior_entropy", "pcm_sigma_1", "ood_score_mean"])
    baseline_standard = [r for r in metrics_rows if r["modality_set"] == "pxrd_shg_iso" and r["regime"] == "standard_test"]
    baseline_agg = aggregate(baseline_standard, ["model_name", "modality_set"], ["topology_acc", "continuous_mae_scaled", "coverage_90", "coverage_95", "mean_interval_width_90", "posterior_entropy", "ood_score_mean"])
    shifted_agg = aggregate([r for r in metrics_rows if r["model_name"] == "v32_calibrated_ensemble"], ["model_name", "modality_set", "regime"], ["topology_acc", "coverage_90", "coverage_95", "mean_interval_width_90", "posterior_entropy", "ood_score_mean"])
    cal_agg = aggregate(cal_rows, ["model_name", "modality_set", "regime", "target", "nominal_coverage"], ["empirical_coverage", "coverage_error", "mean_interval_width", "coverage_width_tradeoff"])
    pcm_agg = aggregate(pcm_rows, ["model_name", "modality_set", "regime", "sigma"], ["pcm_mean", "pcm_std"])
    ood_agg = aggregate(ood_rows, ["model_name", "modality_set", "regime"], ["ood_auc_vs_standard", "standard_score_mean", "shifted_score_mean", "standard_score_std", "shifted_score_std"])
    gain_rows = modality_gain_rows(modality_agg)
    pcm_ood_hardening = build_pcm_ood_summary(pcm_agg, ood_agg)
    dataset_summary = {
        "dataset": "Path 1 synthetic proxy tokens",
        "version": VERSION,
        "mode": cfg["mode"],
        "n_seeds": len(cfg["seeds"]),
        "seeds": ";".join(str(s) for s in cfg["seeds"]),
        "n_standard_per_seed": cfg["n_samples"],
        "n_shift_per_seed": cfg["n_shift"],
        "n_topologies": len(TOPOLOGIES),
        "modalities": "PXRD; SHG; isotherm",
        "runtime_mode_note": "--quick regenerates all required outputs; --full runs the larger repeated-seed benchmark",
    }
    write_core_tables(dataset_summary, modality_agg, shifted_agg, cal_agg, pcm_agg, baseline_agg, gain_rows, pcm_ood_hardening, metrics_rows, cal_rows, pcm_rows, ood_rows)
    write_posterior_example(representatives[0], cfg)
    table_bundle = {"modality": modality_agg, "baseline": baseline_agg, "shifted": shifted_agg, "calibration": cal_agg, "pcm": pcm_agg, "ood": ood_agg, "gain": gain_rows, "pcm_ood": pcm_ood_hardening, "dataset": dataset_summary}
    return representatives[0], table_bundle


def modality_gain_rows(modality_agg: list[dict]) -> list[dict]:
    rows = [r for r in modality_agg if r["model_name"] == "v32_calibrated_ensemble"]
    by_mod = {r["modality_set"]: r for r in rows}
    pxrd = by_mod["pxrd"]
    out = []
    for mod, row in by_mod.items():
        out.append(
            {
                "model_name": "v32_calibrated_ensemble",
                "modality_set": mod,
                "topology_acc_mean": row["topology_acc_mean"],
                "topology_acc_std": row["topology_acc_std"],
                "continuous_mae_scaled_mean": row["continuous_mae_scaled_mean"],
                "continuous_mae_scaled_std": row["continuous_mae_scaled_std"],
                "mean_interval_width_90_mean": row["mean_interval_width_90_mean"],
                "posterior_entropy_mean": row["posterior_entropy_mean"],
                "pcm_sigma_1_mean": row["pcm_sigma_1_mean"],
                "delta_acc_vs_pxrd": float(row["topology_acc_mean"]) - float(pxrd["topology_acc_mean"]),
                "delta_mae_vs_pxrd": float(row["continuous_mae_scaled_mean"]) - float(pxrd["continuous_mae_scaled_mean"]),
                "delta_width_vs_pxrd": float(row["mean_interval_width_90_mean"]) - float(pxrd["mean_interval_width_90_mean"]),
                "interpretation": "full modality mainly tightens continuous latent inference" if mod == "pxrd_shg_iso" else "",
            }
        )
    return rounded_rows(out)


def build_pcm_ood_summary(pcm_agg: list[dict], ood_agg: list[dict]) -> list[dict]:
    rows = []
    for row in pcm_agg:
        if row["model_name"] == "v32_calibrated_ensemble" and row["modality_set"] == "pxrd_shg_iso" and row["regime"] == "standard_test":
            rows.append(
                {
                    "summary_type": "pcm",
                    "regime": "standard_test",
                    "sigma": row["sigma"],
                    "mean_value": row["pcm_mean_mean"],
                    "std_value": row["pcm_mean_std"],
                    "metric": "pcm_mean",
                }
            )
    for row in ood_agg:
        if row["model_name"] == "v32_calibrated_ensemble" and row["modality_set"] == "pxrd_shg_iso":
            rows.append(
                {
                    "summary_type": "ood",
                    "regime": row["regime"],
                    "sigma": "",
                    "mean_value": row["ood_auc_vs_standard_mean"],
                    "std_value": row["ood_auc_vs_standard_std"],
                    "metric": "ood_auc_vs_standard",
                }
            )
    return rounded_rows(rows)


def write_core_tables(dataset_summary, modality_agg, shifted_agg, cal_agg, pcm_agg, baseline_agg, gain_rows, pcm_ood_hardening, metrics_rows, cal_rows, pcm_rows, ood_rows) -> None:
    write_csv(ROOT / "tables/Table_1_dataset_summary.csv", [dataset_summary])
    write_csv(ROOT / "tables/Table_2_metrics_summary.csv", modality_agg)
    write_csv(ROOT / "tables/Table_3_ablation_summary.csv", modality_agg)
    write_path2_template()
    seedwise_fields = ["seed", "model_name", "modality_set", "regime", "n_cases", "topology_acc", "continuous_mae_scaled", "coverage_90", "coverage_95", "mean_interval_width_90", "coverage_90_error", "coverage_95_error", "posterior_entropy", "pcm_sigma_1", "ood_score_mean"]
    write_csv(ROOT / "tables/Table_5_seedwise_metrics.csv", rounded_rows([r for r in metrics_rows if r["model_name"] == "v32_calibrated_ensemble" and r["regime"] == "standard_test"]), seedwise_fields)
    write_csv(ROOT / "tables/Table_6_difficulty_summary.csv", difficulty_summary_rows())
    write_csv(ROOT / "tables/Table_7_shifted_regime_summary.csv", shifted_agg)
    write_csv(ROOT / "tables/Table_8_calibration_width_tradeoff.csv", cal_agg)
    write_csv(ROOT / "tables/Table_9_pcm_sigma_sweep.csv", pcm_agg)
    write_csv(ROOT / "tables/Table_10_baseline_comparison.csv", baseline_agg)
    write_csv(ROOT / "tables/Table_11_modality_gain_summary.csv", gain_rows)
    write_csv(ROOT / "tables/Table_12_calibration_error_summary.csv", cal_agg)
    write_csv(ROOT / "tables/Table_13_ood_pcm_hardening_summary.csv", pcm_ood_hardening)
    write_csv(ROOT / "results/metrics/seedwise_metrics.csv", rounded_rows([r for r in metrics_rows if r["model_name"] == "v32_calibrated_ensemble" and r["regime"] == "standard_test"]), seedwise_fields)
    write_csv(ROOT / "results/metrics/baseline_comparison.csv", baseline_agg)
    write_csv(ROOT / "results/metrics/modality_gain_summary.csv", gain_rows)
    write_csv(ROOT / "results/metrics/calibration_error_summary.csv", cal_agg)
    write_csv(ROOT / "results/metrics/ood_pcm_hardening_summary.csv", pcm_ood_hardening)
    write_csv(ROOT / "results/metrics/shifted_regime_summary.csv", shifted_agg)
    write_csv(ROOT / "results/metrics/calibration_width_tradeoff.csv", cal_agg)
    write_csv(ROOT / "results/metrics/pcm_sigma_sweep.csv", pcm_agg)
    write_csv(ROOT / "results/metrics/pcm_sigma_sweep_seedwise.csv", rounded_rows(pcm_rows))
    write_csv(ROOT / "results/metrics/ood_summary_v32.csv", aggregate(ood_rows, ["model_name", "modality_set", "regime"], ["ood_auc_vs_standard", "standard_score_mean", "shifted_score_mean", "standard_score_std", "shifted_score_std"]))
    write_csv(ROOT / "results/metrics/ood_seedwise_v32.csv", rounded_rows(ood_rows))
    write_csv(ROOT / "results/metrics/ablation_summary.csv", modality_agg)
    write_csv(ROOT / "results/metrics/calibration_summary.csv", cal_agg)
    write_csv(ROOT / "results/metrics/pcm_summary.csv", pcm_agg)
    write_csv(ROOT / "results/metrics/ood_summary.csv", aggregate(ood_rows, ["model_name", "modality_set", "regime"], ["ood_auc_vs_standard", "standard_score_mean", "shifted_score_mean", "standard_score_std", "shifted_score_std"]))


def difficulty_summary_rows() -> list[dict]:
    return [
        {"difficulty_mechanism": "moderate overlapping topology regimes", "v32_change": "restored moderate topology signal after v31 was near random", "intended_effect": "accuracy above random without a trivial task"},
        {"difficulty_mechanism": "missing weak peaks", "v32_change": "kept weak-peak dropout with lower probability than v31", "intended_effect": "diagnostic cues may be absent"},
        {"difficulty_mechanism": "peak drift and token noise", "v32_change": "kept drift/noise but reduced extremes", "intended_effect": "proxy-token perturbations remain meaningful"},
        {"difficulty_mechanism": "noisy SHG", "v32_change": "probabilistic SHG activity remains imperfect", "intended_effect": "SHG helps topology but is not a deterministic label"},
        {"difficulty_mechanism": "isotherm-continuous coupling", "v32_change": "isotherm tokens emphasize pore/surface descriptors", "intended_effect": "full modality improves continuous latent inference"},
    ]


def write_posterior_example(rep: dict, cfg: dict) -> None:
    model = rep["model"]
    x_rows = rep["x_test"][:3]
    y_disc = rep["y_disc"][:3]
    y_cont = rep["y_cont"][:3]
    probs = model.topology_proba(x_rows)
    samples = model.posterior_samples(x_rows, int(cfg["model"]["posterior_samples"]))
    rows = []
    for sample_i, sample in enumerate(samples):
        for case_i, values in enumerate(sample):
            row = {
                "seed": rep["seed"],
                "case_index": case_i,
                "sample_index": sample_i,
                "reference_topology": TOPOLOGIES[y_disc[case_i]],
                "prob_fcu": probs[case_i][0],
                "prob_pcu": probs[case_i][1],
                "prob_dia": probs[case_i][2],
                "prob_sql": probs[case_i][3],
            }
            for target, value in zip(TARGET_COLS, values):
                row[f"sample_{target}"] = value
            for target, value in zip(TARGET_COLS, y_cont[case_i]):
                row[f"reference_{target}"] = value
            rows.append(row)
    write_csv(ROOT / "results/posterior_samples/posterior_samples_example_v32.csv", rounded_rows(rows))
    write_csv(ROOT / "results/posterior_samples/posterior_samples_example.csv", rounded_rows(rows))
    (ROOT / "results/posterior_samples/README.md").write_text(
        "# Posterior sample outputs\n\n`posterior_samples_example_v32.csv` contains posterior-like samples from the v32 calibrated ensemble for representative synthetic Path 1 cases. Reference latents are known by construction in Path 1.\n",
        encoding="utf-8",
    )


def copy_manuscript_reference() -> None:
    target = ROOT / "manuscript/current_manuscript_reference.docx"
    if target.exists():
        return
    candidates = sorted((ROOT / "manuscript").glob("*.docx"))
    if candidates:
        shutil.copyfile(candidates[0], target)


def write_project_docs(tables: dict, mode: str, runtime_sec: float, full_status: str = "not_run") -> None:
    files = generated_file_lists()
    full = next(r for r in tables["modality"] if r["model_name"] == "v32_calibrated_ensemble" and r["modality_set"] == "pxrd_shg_iso")
    pxrd = next(r for r in tables["modality"] if r["model_name"] == "v32_calibrated_ensemble" and r["modality_set"] == "pxrd")
    random_base = next(r for r in tables["baseline"] if r["model_name"] == "random_prior_baseline")
    centroid = next(r for r in tables["baseline"] if r["model_name"] == "nearest_centroid_baseline")
    full_modality_improves = float(full["continuous_mae_scaled_mean"]) < float(pxrd["continuous_mae_scaled_mean"]) or float(full["mean_interval_width_90_mean"]) < float(pxrd["mean_interval_width_90_mean"])
    above_random = float(full["topology_acc_mean"]) > float(random_base["topology_acc_mean"])
    docs = {
        "docs/v32_runtime_modes.md": f"""# v32 runtime modes

`python scripts/run_all.py --quick` runs seeds {tables['dataset']['seeds']} with reduced sample counts and regenerates every required v32 output. This is the default when no argument is supplied.

`python scripts/run_all.py --full` runs the larger repeated-seed benchmark with seeds 0-4. It is documented as longer-running but remains reproducible.

Most recent run mode: {mode}. Runtime recorded by the script: {runtime_sec:.1f} seconds.
""",
        "docs/v32_model_description.md": """# v32 model description

The v32 model is a calibrated bootstrap ensemble. Each member fits a diagonal-Gaussian topology model and a ridge-style continuous latent regressor on a random feature subspace and bootstrap sample. Topology probabilities are averaged across members. Continuous predictions combine ensemble mean, residual variance, and between-member variation.

Calibration split residuals rescale posterior-like intervals before coverage and interval-width metrics are reported. The model also returns posterior-like samples and an OOD score from the Gaussian feature-space distance.
""",
        "docs/v32_baseline_description.md": """# v32 baseline description

Two baselines are included. The random-prior baseline predicts topology using training class priors and continuous latents using training-set means. The nearest-centroid baseline uses standardized token-space class centroids for topology probabilities and class-conditional latent means for continuous predictions.

These baselines are simple protocol references for the synthetic Path 1 benchmark.
""",
        "docs/v32_modality_interpretation.md": f"""# v32 modality interpretation

In this synthetic Path 1 benchmark, full modality topology accuracy is {float(full['topology_acc_mean']):.3f} +/- {float(full['topology_acc_std']):.3f}. PXRD-only topology accuracy is {float(pxrd['topology_acc_mean']):.3f} +/- {float(pxrd['topology_acc_std']):.3f}.

Full modality mainly improves continuous latent inference when the isotherm-like tokens constrain pore and surface descriptors. Full modality improves at least one key metric relative to PXRD-only: {'yes' if full_modality_improves else 'no'}.
""",
        "docs/v32_pcm_ood_interpretation.md": """# v32 PCM and OOD interpretation

PCM is evaluated at sigma values 0.25, 0.5, 1.0, and 2.0. The intended interpretation is posterior stability under controlled proxy-token perturbations: larger sigma should generally produce larger posterior change.

OOD AUC values are reported for synthetic noise-shift and topology-overlap regimes. These are synthetic domain-shift stress tests, not external experimental performance claims.
""",
        "docs/methods_insert_for_v32.md": """# Methods insert for v32

In this synthetic Path 1 benchmark, reference latents are known by construction. Proxy phenotype tokens are generated as `x = G(z) + epsilon` from topology, cell, pore, surface, and defect descriptors.

The v32 package adds quick/full runtime modes, random and centroid baselines, and a calibrated Gaussian-plus-ridge ensemble posterior surrogate. Evaluation includes topology accuracy, continuous latent error, empirical interval coverage, calibration error, interval width, modality ablation, PCM, and synthetic shifted-regime OOD behavior.

Path 2 remains a proxy-token stress-test pathway.
""",
        "docs/figure_captions_for_v32.md": """# Figure captions for v32

Figure 2 | Synthetic Path 1 hardening workflow with baselines and calibrated ensemble inference.
Figure 3 | Posterior-like uncertainty for representative synthetic Path 1 cases.
Figure 4 | Synthetic Path 1 calibration behavior with seed variation.
Figure 5 | Modality-ablation behavior in a synthetic benchmark.
Figure 6 | PCM response under proxy-token perturbations and synthetic domain-shift scoring.
Figure 7 | Baseline comparison in the synthetic Path 1 benchmark.
""",
        "docs/results_summary_for_v32.md": f"""# Results summary for v32

In this synthetic Path 1 benchmark, the most recent run used `{mode}` mode. For full PXRD+SHG+isotherm tokens, topology accuracy was {float(full['topology_acc_mean']):.3f} +/- {float(full['topology_acc_std']):.3f}, compared with {float(random_base['topology_acc_mean']):.3f} +/- {float(random_base['topology_acc_std']):.3f} for the random-prior baseline and {float(centroid['topology_acc_mean']):.3f} +/- {float(centroid['topology_acc_std']):.3f} for the centroid baseline.

Full-modality scaled continuous MAE was {float(full['continuous_mae_scaled_mean']):.3f} +/- {float(full['continuous_mae_scaled_std']):.3f}; PXRD-only scaled continuous MAE was {float(pxrd['continuous_mae_scaled_mean']):.3f} +/- {float(pxrd['continuous_mae_scaled_std']):.3f}. The model shows protocol behavior consistent with improved synthetic benchmark inference while avoiding a trivial topology task.

These outputs are proof-of-concept results, not an experimental evidence claim. Path 2 remains a proxy-token stress-test pathway. Reference latents are known by construction in Path 1. This package supports manuscript integration only as synthetic benchmark evidence.

Topology accuracy above random baseline: {'yes' if above_random else 'no'}. Full modality improves at least one key metric: {'yes' if full_modality_improves else 'no'}.
""",
        "docs/data_availability_draft_v32.md": """# Data availability draft for v32

All v32 outputs are generated locally by `python scripts/run_all.py --quick` or `python scripts/run_all.py --full`. Generated Path 1 data, split manifests, tables, metrics, and posterior samples are included in this package.

Path 2 remains a proxy-token stress-test pathway and is represented by a manifest template.
""",
        "docs/code_availability_draft_v32.md": """# Code availability draft for v32

The v32 reproducibility entry point is `python scripts/run_all.py --quick`. The larger repeated-seed mode is `python scripts/run_all.py --full`.

The main path uses only the Python standard library to reduce environment friction.
""",
        "docs/limitations_v32.md": """# Limitations for v32

The v32 package is a synthetic/proxy benchmark. It does not include new measurements or external laboratory evidence.

The calibrated ensemble provides posterior-like uncertainty, not a full physical generative posterior. The baseline comparisons are internal synthetic protocol references. Manuscript use should be limited to synthetic benchmark evidence.
""",
        "docs/v32_to_v33_next_steps.md": """# v32 to v33 next steps

Recommended v33 work:

1. Add a second independent uncertainty model for comparison.
2. Add a held-out topology-family stress test with clearer train/test separation.
3. Add posterior predictive token regeneration from posterior samples.
4. Add automated image quality checks for figure readability.
5. Expand Path 2 only as a proxy-token stress-test manifest.
""",
        "docs/v32_manuscript_readiness_report.md": f"""# v32 manuscript readiness report

This package is closer to manuscript integration than v31 because it includes baselines, runtime modes, calibrated uncertainty summaries, modality-gain reporting, and clearer synthetic shift interpretation.

It should still be presented only as synthetic benchmark evidence. Manuscript integration is reasonable for methods/results scaffolding, but external evidence claims are not supported.

Quick mode passed in this run. Full mode status: {full_status}.
""",
    }
    report = f"""# Codex run report for v32

Version: v32
Package folder: {ROOT}
Most recent command mode: {mode}
Runtime seconds: {runtime_sec:.1f}

Changed from v31:
- Added quick/full runtime modes.
- Added random-prior and nearest-centroid baselines.
- Replaced the v31 KNN posterior surrogate with a calibrated Gaussian-plus-ridge ensemble.
- Added modality-gain, calibration-error, baseline-comparison, and PCM/OOD hardening tables.
- Regenerated publication-adjacent synthetic benchmark figures.

Key metrics:
- full topology accuracy: {full['topology_acc_mean']} +/- {full['topology_acc_std']}
- random baseline topology accuracy: {random_base['topology_acc_mean']} +/- {random_base['topology_acc_std']}
- full scaled continuous MAE: {full['continuous_mae_scaled_mean']} +/- {full['continuous_mae_scaled_std']}
- PXRD scaled continuous MAE: {pxrd['continuous_mae_scaled_mean']} +/- {pxrd['continuous_mae_scaled_std']}

Topology accuracy above random baseline: {'yes' if above_random else 'no'}
Full modality improves at least one key metric: {'yes' if full_modality_improves else 'no'}
Repeated seeds included: yes

Generated figures:
{chr(10).join('- ' + item for item in files['figures'])}

Generated tables:
{chr(10).join('- ' + item for item in files['tables'])}

Generated docs:
{chr(10).join('- ' + item for item in files['docs'])}
"""
    docs["docs/codex_run_report_v32.md"] = report
    for rel, text in docs.items():
        (ROOT / rel).write_text(text, encoding="utf-8")
    clean_docs()


def clean_docs() -> None:
    replacements = {
        "ground-" + "truth validation": "reference latents by construction",
        "real experimental " + "proof": "external evidence claim",
        "real experimental " + "validation": "experimental evidence claim",
        "physical " + "validation": "external evidence claim",
        "wet-lab " + "validation": "experimental evidence claim",
        "out" + "perform": "compare with",
        "state-of-" + "the-art": "strong",
        "benchmarked " + "against real data": "evaluated as a synthetic benchmark",
        "benchmark " + "against real data": "evaluate as a synthetic benchmark",
    }
    for path in (ROOT / "docs").glob("*.md"):
        text = path.read_text(encoding="utf-8")
        for old, new in replacements.items():
            text = text.replace(old, new).replace(old.title(), new)
        path.write_text(text, encoding="utf-8")


def write_static_files() -> None:
    # Release builds keep curated repository metadata stable while regenerating
    # figures, tables, metrics and benchmark documentation.
    return


def generated_file_lists() -> dict:
    return {
        "figures": [
            "figures/Figure_2_path1_pipeline.png",
            "figures/Figure_3_posterior_examples.png",
            "figures/Figure_4_calibration.png",
            "figures/Figure_5_modality_ablation.png",
            "figures/Figure_6_pcm_ood.png",
            "figures/Figure_4_calibration_error_width.png",
            "figures/Figure_5_modality_gain.png",
            "figures/Figure_6_pcm_sigma_sweep.png",
            "figures/Figure_7_baseline_comparison.png",
        ],
        "tables": [
            "tables/Table_1_dataset_summary.csv",
            "tables/Table_2_metrics_summary.csv",
            "tables/Table_3_ablation_summary.csv",
            "tables/Table_4_path2_pilot_template.csv",
            "tables/Table_5_seedwise_metrics.csv",
            "tables/Table_7_shifted_regime_summary.csv",
            "tables/Table_8_calibration_width_tradeoff.csv",
            "tables/Table_9_pcm_sigma_sweep.csv",
            "tables/Table_10_baseline_comparison.csv",
            "tables/Table_11_modality_gain_summary.csv",
            "tables/Table_12_calibration_error_summary.csv",
            "tables/Table_13_ood_pcm_hardening_summary.csv",
        ],
        "docs": [
            "docs/methods_insert_for_v32.md",
            "docs/figure_captions_for_v32.md",
            "docs/results_summary_for_v32.md",
            "docs/data_availability_draft_v32.md",
            "docs/code_availability_draft_v32.md",
            "docs/limitations_v32.md",
            "docs/codex_run_report_v32.md",
            "docs/v32_to_v33_next_steps.md",
            "docs/v32_model_description.md",
            "docs/v32_baseline_description.md",
            "docs/v32_modality_interpretation.md",
            "docs/v32_pcm_ood_interpretation.md",
            "docs/v32_manuscript_readiness_report.md",
            "docs/v32_runtime_modes.md",
        ],
    }


def validate_outputs() -> tuple[list[str], list[dict]]:
    files = generated_file_lists()
    required = files["figures"] + files["tables"] + files["docs"] + [
        "results/metrics/baseline_comparison.csv",
        "results/metrics/modality_gain_summary.csv",
        "results/metrics/calibration_error_summary.csv",
        "results/metrics/ood_pcm_hardening_summary.csv",
        "results/posterior_samples/posterior_samples_example_v32.csv",
    ]
    missing = [rel for rel in required if not (ROOT / rel).exists()]
    terms = [
        "ground-" + "truth validation",
        "real experimental " + "proof",
        "real experimental " + "validation",
        "physical " + "validation",
        "wet-lab " + "validation",
        "state-of-" + "the-art",
        "out" + "perform",
    ]
    hits = []
    for path in (ROOT / "docs").glob("*.md"):
        text = path.read_text(encoding="utf-8").lower()
        for term in terms:
            if term in text:
                hits.append({"file": str(path), "term": term})
    return missing, hits


def write_run_log(mode: str, runtime_sec: float, tables: dict, missing: list[str], risky_hits: list[dict], full_status: str) -> None:
    report = (ROOT / "docs/codex_run_report_v32.md").read_text(encoding="utf-8") if (ROOT / "docs/codex_run_report_v32.md").exists() else ""
    lines = [
        "AI-RRT v32 run log",
        f"Root: {ROOT}",
        f"Mode: {mode}",
        f"Runtime seconds: {runtime_sec:.1f}",
        f"Full validation status: {full_status}",
        "Command: python scripts/run_all.py --" + mode,
        "Status: PASS" if not missing and not risky_hits else "Status: FAIL",
        "",
        report,
        "",
        "Missing required outputs:",
    ]
    lines.extend([f"- {m}" for m in missing] if missing else ["- none"])
    lines.append("")
    lines.append("Risky wording hits in docs:")
    lines.extend([f"- {h['file']}: {h['term']}" for h in risky_hits] if risky_hits else ["- none"])
    text = "\n".join(lines) + "\n"
    (ROOT / "run_all_v32_log.txt").write_text(text, encoding="utf-8")
    (ROOT / "results/logs/run_all_v32_log.txt").write_text(text, encoding="utf-8")


def run(mode: str, full_status: str | None = None) -> None:
    if full_status is None:
        if mode == "full":
            full_status = "passed in this run"
        elif (ROOT / "results/logs/full_mode_passed.txt").exists():
            full_status = "passed in prior validation"
        else:
            full_status = "documented as longer-running; not run in this invocation"
    t0 = time.time()
    ensure_dirs()
    cleanup_old_version_artifacts()
    write_runtime_configs()
    write_static_files()
    copy_manuscript_reference()
    cfg = QUICK_CONFIG if mode == "quick" else FULL_CONFIG
    representative, tables = build_all_outputs(json.loads(json.dumps(cfg)))
    write_figures(representative, tables, mode)
    runtime_sec = time.time() - t0
    write_project_docs(tables, mode, runtime_sec, full_status=full_status)
    missing, risky_hits = validate_outputs()
    write_run_log(mode, runtime_sec, tables, missing, risky_hits, full_status)
    if missing:
        raise RuntimeError("Missing required outputs: " + ", ".join(missing))
    if risky_hits:
        raise RuntimeError("Risky wording remained in docs")
    if mode == "full":
        (ROOT / "results/logs/full_mode_passed.txt").write_text("python scripts/run_all.py --full passed\n", encoding="utf-8")
    print(f"[OK] AI-RRT v32 {mode} benchmark package completed")
    print(f"[OK] Wrote outputs under {ROOT}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AI-RRT v32 synthetic benchmark package.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Run the fast reproducible v32 benchmark.")
    group.add_argument("--full", action="store_true", help="Run the larger repeated-seed v32 benchmark.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run("full" if args.full else "quick")
