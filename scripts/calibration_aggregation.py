from __future__ import annotations

import math
from statistics import mean, stdev
from typing import Iterable


CONTINUOUS_TARGETS = (
    "a",
    "b",
    "c",
    "defect_fraction",
    "pore_diameter",
    "surface_area",
)
NOMINAL_LEVELS = (0.50, 0.80, 0.90, 0.95)
AGGREGATION_RULE = (
    "Mean target-level coverage is first calculated within each seed; the "
    "reported uncertainty is the sample standard deviation of these ten "
    "seed-level means."
)
UNCERTAINTY_DEFINITION = (
    "Sample standard deviation across ten seed-level means (ddof=1)."
)


def _key(row: dict[str, object]) -> tuple[int, str, float]:
    return int(row["seed"]), str(row["target"]), float(row["nominal_level"])


def aggregate_target_coverage_by_seed(
    rows: Iterable[dict[str, object]],
    *,
    expected_seeds: Iterable[int] = range(10),
    expected_targets: Iterable[str] = CONTINUOUS_TARGETS,
    expected_levels: Iterable[float] = NOMINAL_LEVELS,
    expected_profile: str = "full",
) -> dict[str, list[dict[str, object]]]:
    """Aggregate canonical seed/target coverage rows with strict validation."""
    expected_seed_set = {int(seed) for seed in expected_seeds}
    expected_target_set = {str(target) for target in expected_targets}
    expected_level_set = {float(level) for level in expected_levels}
    normalized: list[dict[str, object]] = []
    seen: set[tuple[int, str, float]] = set()
    for source in rows:
        row = dict(source)
        key = _key(row)
        if key in seen:
            raise ValueError(f"duplicate seed-target-level row: {key}")
        seen.add(key)
        seed, target, level = key
        profile = str(row.get("source_profile", row.get("profile", "")))
        if profile != expected_profile:
            raise ValueError(
                f"manuscript aggregation requires source_profile={expected_profile!r}; "
                f"found {profile!r} for {key}"
            )
        if seed not in expected_seed_set:
            raise ValueError(f"unexpected seed {seed}; expected {sorted(expected_seed_set)}")
        if target not in expected_target_set:
            raise ValueError(f"unexpected target {target!r}; expected {sorted(expected_target_set)}")
        if level not in expected_level_set:
            raise ValueError(f"unexpected nominal level {level}")
        coverage = float(row["empirical_coverage"])
        if not math.isfinite(coverage):
            raise ValueError(f"non-finite empirical coverage for {key}")
        normalized.append(
            {
                "seed": seed,
                "target": target,
                "nominal_level": level,
                "empirical_coverage": coverage,
                "source_profile": profile,
            }
        )

    expected_keys = {
        (seed, target, level)
        for seed in expected_seed_set
        for target in expected_target_set
        for level in expected_level_set
    }
    actual_keys = {_key(row) for row in normalized}
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing:
        raise ValueError(f"incomplete target coverage; missing rows: {missing}")
    if extra:
        raise ValueError(f"unexpected target coverage rows: {extra}")

    seed_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for level in sorted(expected_level_set):
        level_rows = [row for row in normalized if row["nominal_level"] == level]
        seed_means: list[float] = []
        for seed in sorted(expected_seed_set):
            values = [
                float(row["empirical_coverage"])
                for row in level_rows
                if int(row["seed"]) == seed
            ]
            if len(values) != len(expected_target_set):
                raise ValueError(
                    f"seed {seed} nominal level {level} has {len(values)} targets; "
                    f"expected {len(expected_target_set)}"
                )
            seed_mean = mean(values)
            seed_means.append(seed_mean)
            seed_rows.append(
                {
                    "seed": seed,
                    "nominal_level": level,
                    "n_targets": len(expected_target_set),
                    "seed_mean_target_coverage": seed_mean,
                    "aggregation_stage": "within_seed_mean_across_targets",
                    "source_profile": expected_profile,
                }
            )
        summary_rows.append(
            {
                "nominal_level": level,
                "empirical_coverage_mean": mean(seed_means),
                "empirical_coverage_seed_sample_sd": stdev(seed_means),
                "n_seeds": len(expected_seed_set),
                "n_targets_per_seed": len(expected_target_set),
                "aggregation_rule": AGGREGATION_RULE,
                "uncertainty_definition": UNCERTAINTY_DEFINITION,
                "source_profile": expected_profile,
            }
        )
    return {"seed_aggregate_rows": seed_rows, "summary_rows": summary_rows}
