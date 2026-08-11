from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
from pathlib import Path
from statistics import mean, stdev

from calibration_aggregation import (
    CONTINUOUS_TARGETS,
    NOMINAL_LEVELS,
    aggregate_target_coverage_by_seed,
)


def synthetic_rows() -> list[dict[str, object]]:
    rows = []
    for seed, target, level in itertools.product(range(10), CONTINUOUS_TARGETS, NOMINAL_LEVELS):
        target_index = CONTINUOUS_TARGETS.index(target)
        level_index = NOMINAL_LEVELS.index(level)
        interaction = 0.0004 * (((seed + 2 * target_index) % 5) - 2)
        value = 0.45 + 0.01 * level_index + 0.002 * seed * (1.0 + 0.1 * target_index) + 0.001 * target_index + interaction
        rows.append(
            {
                "seed": seed,
                "target": target,
                "nominal_level": level,
                "empirical_coverage": value,
                "source_profile": "full",
            }
        )
    return rows


def expect_failure(rows: list[dict[str, object]], fragment: str) -> None:
    try:
        aggregate_target_coverage_by_seed(rows)
    except ValueError as exc:
        if fragment not in str(exc):
            raise AssertionError(f"failure did not contain {fragment!r}: {exc}") from exc
    else:
        raise AssertionError(f"expected ValueError containing {fragment!r}")


def load_source(path: Path) -> list[dict[str, object]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def run(source_path: Path | None) -> list[dict[str, object]]:
    rows = synthetic_rows()
    result = aggregate_target_coverage_by_seed(rows)
    summary = {float(row["nominal_level"]): row for row in result["summary_rows"]}
    seed_rows = result["seed_aggregate_rows"]

    values_50 = [float(row["seed_mean_target_coverage"]) for row in seed_rows if float(row["nominal_level"]) == 0.5]
    assert math.isclose(float(summary[0.5]["empirical_coverage_mean"]), mean(values_50))
    assert math.isclose(float(summary[0.5]["empirical_coverage_seed_sample_sd"]), stdev(values_50))
    assert int(summary[0.5]["n_seeds"]) == 10
    assert int(summary[0.5]["n_targets_per_seed"]) == 6
    assert "sample standard deviation" in str(summary[0.5]["aggregation_rule"])
    assert "ddof=1" in str(summary[0.5]["uncertainty_definition"])

    target_specific_sds = []
    for target in CONTINUOUS_TARGETS:
        target_values = [float(row["empirical_coverage"]) for row in rows if row["target"] == target and float(row["nominal_level"]) == 0.5]
        target_specific_sds.append(stdev(target_values))
    old_wrong_quantity = mean(target_specific_sds)
    assert not math.isclose(old_wrong_quantity, float(summary[0.5]["empirical_coverage_seed_sample_sd"]))
    assert "empirical_coverage_std" not in summary[0.5]

    shuffled = rows[:]
    random.Random(6801).shuffle(shuffled)
    shuffled_result = aggregate_target_coverage_by_seed(shuffled)
    assert shuffled_result == result

    missing = rows[:-1]
    expect_failure(missing, "incomplete target coverage")
    duplicate = rows + [dict(rows[0])]
    expect_failure(duplicate, "duplicate seed-target-level row")
    smoke = [dict(rows[0], source_profile="smoke_test")] + rows[1:]
    expect_failure(smoke, "source_profile='full'")

    records: list[dict[str, object]] = [
        {"test": "aggregate_mean_is_mean_of_ten_seed_means", "status": "PASS"},
        {"test": "aggregate_sample_sd_is_ddof_1_across_seed_means", "status": "PASS"},
        {"test": "old_mean_target_specific_sd_not_used", "status": "PASS"},
        {"test": "seed_order_invariant", "status": "PASS"},
        {"test": "target_order_invariant", "status": "PASS"},
        {"test": "missing_target_fails", "status": "PASS"},
        {"test": "duplicate_seed_target_level_fails", "status": "PASS"},
        {"test": "smoke_test_profile_fails", "status": "PASS"},
        {"test": "n_seeds_exactly_10", "status": "PASS"},
        {"test": "n_targets_exactly_6", "status": "PASS"},
    ]

    if source_path is not None:
        canonical = load_source(source_path)
        canonical_result = aggregate_target_coverage_by_seed(
            [
                {
                    "seed": row["seed"],
                    "target": row["target"],
                    "nominal_level": row["nominal_coverage"],
                    "empirical_coverage": row["empirical_coverage"],
                    "source_profile": row["source_profile"],
                }
                for row in canonical
                if row["model_name"] == "v32_calibrated_ensemble"
                and row["modality_set"] == "pxrd_shg_iso"
                and row["regime"] == "standard_test"
            ]
        )
        assert all(int(row["n_seeds"]) == 10 for row in canonical_result["summary_rows"])
        assert all(int(row["n_targets_per_seed"]) == 6 for row in canonical_result["summary_rows"])
        records.append({"test": "canonical_full_source_reproduces_10x6", "status": "PASS"})

    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    records = run(args.source)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# AI-RRT synthetic benchmark v1.0.2-alpha calibration aggregation test report",
            "",
            "Deterministic standalone validation of `aggregate_target_coverage_by_seed`.",
            "",
            f"- Test count: {len(records)}",
            "- Result: PASS",
            "- Expected seeds: 10 (0-9)",
            "- Expected continuous targets: 6",
            "- Nominal levels: 0.50, 0.80, 0.90, 0.95",
            "- Uncertainty: sample standard deviation with ddof=1 across seed-level target means.",
            "",
            "| Test | Status |",
            "|---|---|",
        ] + [f"| {row['test']} | {row['status']} |" for row in records]
        args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        with args.audit.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["test", "status", "formula", "evidence"])
            writer.writeheader()
            for row in records:
                writer.writerow(
                    {
                        "test": row["test"],
                        "status": row["status"],
                        "formula": "within-seed target mean; across-seed mean and stdev(ddof=1)",
                        "evidence": "standalone deterministic assertion",
                    }
                )
    print(f"PASS: {len(records)} aggregation tests")


if __name__ == "__main__":
    main()
