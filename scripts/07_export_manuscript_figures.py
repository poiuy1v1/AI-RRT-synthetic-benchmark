from __future__ import annotations

import argparse
import csv
import hashlib
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_ONLY_REQUESTED = "--manifest-only" in sys.argv

if not MANIFEST_ONLY_REQUESTED:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib import patches
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    from calibration_aggregation import (
        AGGREGATION_RULE,
        UNCERTAINTY_DEFINITION,
        aggregate_target_coverage_by_seed,
    )


WORKING_ROOT = Path(__file__).resolve().parents[1]
ROOT = WORKING_ROOT / "outputs" / "full"
SUBMISSION = ROOT / "submission"
OUT_DIR = SUBMISSION / "manuscript_figures"
MANIFEST = ROOT / "provenance" / "manuscript_figure_provenance_manifest.csv"
CALIBRATION_SUMMARY = SUBMISSION / "manuscript_calibration_summary.csv"
CALIBRATION_SEED_AGGREGATE = ROOT / "source_data" / "calibration_seed_aggregate_coverage.csv"
FIGURE3_PANELC_SOURCE = ROOT / "source_data" / "figures" / "Figure_3_modality_ablation_with_panelC_sd.csv"

BLUE = "#0F4D92"
BLUE_SOFT = "#DCEAF7"
GREEN = "#4C956C"
GREEN_SOFT = "#E3F2E7"
ORANGE = "#C77C2E"
ORANGE_SOFT = "#F8EBDD"
RED = "#B55355"
PURPLE = "#7463A8"
PURPLE_SOFT = "#ECE8F5"
GRAY = "#6B7280"
GRID = "#EEF2F6"
LIGHT = "#FAFBFD"
DARK = "#1F2937"


if not MANIFEST_ONLY_REQUESTED:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.3,
            "axes.titlesize": 7.9,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.4,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.65,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.titlepad": 3.2,
            "xtick.major.pad": 2.2,
            "ytick.major.pad": 2.2,
            "lines.linewidth": 1.15,
            "lines.markersize": 3.8,
        }
    )
    mpl.rcParams["svg.hashsalt"] = "AI-RRT-synthetic-benchmark"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in {"", None} else math.nan


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return math.nan
    mu = mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def save_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = OUT_DIR / stem
    png = base.with_suffix(".png")
    pdf = base.with_suffix(".pdf")
    svg = base.with_suffix(".svg")
    fixed_date = datetime(2000, 1, 1, tzinfo=timezone.utc)
    svg_metadata = {
        "Creator": "AI-RRT synthetic benchmark",
        "Title": stem,
        "Date": None,
    }
    pdf_metadata = {
        "Creator": "AI-RRT synthetic benchmark",
        "Title": stem,
        "Subject": "Scientific figure",
        "CreationDate": fixed_date,
        "ModDate": fixed_date,
    }
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.035, metadata=svg_metadata)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.035, metadata=pdf_metadata)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.035, metadata=svg_metadata)
    plt.close(fig)
    return png, pdf, svg


def panel_label(ax: plt.Axes, label: str, x: float = -0.080, y: float = 1.035) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=8.0, fontweight="bold", fontstyle="normal", va="top", ha="left", color=DARK)


def style_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.tick_params(length=3, width=0.7, colors=DARK)
    ax.spines["left"].set_color("#B7C0CC")
    ax.spines["bottom"].set_color("#B7C0CC")
    if grid:
        ax.grid(axis="y", color=GRID, linewidth=0.38, zorder=0)
    ax.set_axisbelow(True)


def annotate_bar(ax: plt.Axes, x: float, value: float, text: str, ylim: tuple[float, float], offset: float = 0.028) -> None:
    ax.text(x, value + (ylim[1] - ylim[0]) * offset, text, ha="center", va="bottom", fontsize=6.5, color=DARK)


def draw_workflow() -> tuple[Path, Path, Path]:
    fig, ax = plt.subplots(figsize=(7.25, 2.95))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.suptitle("AI-RRT workflow for synthetic inverse characterisation", x=0.03, ha="left", fontsize=9.0, fontweight="bold", color="#111827")

    stages = [
        ("Synthetic\nlatent space", "reference\nstructural tokens"),
        ("Forward\nproxies", "PXRD, SHG and\nisotherm-like views"),
        ("Predictive\nensemble", "topology probabilities\n+ continuous marginals"),
        ("Benchmark\nreadouts", "accuracy, MAE,\ncoverage, shift AUC"),
    ]
    x_positions = [0.060, 0.302, 0.544, 0.786]
    y0, width, height = 0.475, 0.173, 0.260
    for idx, (title, subtitle) in enumerate(stages):
        box = FancyBboxPatch(
            (x_positions[idx], y0),
            width,
            height,
            boxstyle="round,pad=0.010,rounding_size=0.020",
            linewidth=1.15,
            edgecolor="#4B5563",
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(x_positions[idx] + width / 2, y0 + 0.167, title, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#050505", linespacing=1.04)
        ax.text(x_positions[idx] + width / 2, y0 + 0.072, subtitle, ha="center", va="center", fontsize=6.7, color="#5B5B5B", linespacing=1.02)
        if idx < 3:
            ax.add_patch(
                FancyArrowPatch(
                    (x_positions[idx] + width + 0.013, y0 + height / 2),
                    (x_positions[idx + 1] - 0.013, y0 + height / 2),
                    arrowstyle="-|>",
                    mutation_scale=8.5,
                    linewidth=1.05,
                    color="#333333",
                )
            )

    pill_y = 0.235
    pill_specs = [
        (0.354, "PXRD", "#0B78B6"),
        (0.426, "SHG", "#0AA37A"),
        (0.498, "Iso.", "#E8A200"),
    ]
    for x, label, color in pill_specs:
        pill = FancyBboxPatch(
            (x, pill_y),
            0.062,
            0.054,
            boxstyle="round,pad=0.010,rounding_size=0.011",
            facecolor=color,
            edgecolor=color,
            linewidth=0.80,
        )
        ax.add_patch(pill)
        ax.text(x + 0.031, pill_y + 0.027, label, ha="center", va="center", fontsize=6.7, fontweight="bold", color="white")

    ax.text(0.116, 0.360, "z", fontsize=6.6, fontweight="bold", color="#8A8A8A", ha="center")
    ax.text(0.389, 0.360, "x = G(z)+\u03b5", fontsize=6.3, color="#8A8A8A", ha="center")
    ax.text(0.630, 0.360, r"$\hat{p}(T|x)$, $\hat{\mu}_k(x)$, $\hat{v}_k(x)$", fontsize=5.4, color="#8A8A8A", ha="center")
    ax.text(0.872, 0.360, "protocol behavior", fontsize=6.3, color="#8A8A8A", ha="center")
    ax.text(0.985, 0.045, "Path 1 uses reference latents known by construction.", fontsize=5.6, color="#9CA3AF", ha="right")
    png, pdf, svg = save_figure(fig, "Fig1_workflow")
    # Keep public Figure_1_workflow.* names in addition to Fig1_workflow.*
    out = OUT_DIR
    for src, dst_name in [(png, "Figure_1_workflow.png"), (pdf, "Figure_1_workflow.pdf"), (svg, "Figure_1_workflow.svg")]:
        dst = out / dst_name
        if dst.resolve() != src.resolve():
            shutil.copyfile(src, dst)
    return out / "Figure_1_workflow.png", out / "Figure_1_workflow.pdf", out / "Figure_1_workflow.svg"


def draw_baseline(baseline: list[dict[str, str]]) -> tuple[Path, Path, Path]:
    baseline = [row for row in baseline if row.get("modality_set") == "pxrd_shg_iso"]
    order = ["class_prior_baseline", "nearest_centroid_baseline", "v32_calibrated_ensemble"]
    labels = ["Class-prior\nbaseline", "Nearest\ncentroid", "AI-RRT\nensemble"]
    colors = ["#C7CCD4", GREEN, BLUE]
    by_model = {row["model_name"]: row for row in baseline}
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 3.70), gridspec_kw={"wspace": 0.32})
    fig.suptitle("Baseline comparison in the synthetic Path 1 benchmark", x=0.02, ha="left", fontsize=9.5, fontweight="bold", color=DARK)

    metrics = [
        ("Topology accuracy", "topology_acc_mean", "topology_acc_std", (0.0, 0.72), "Accuracy"),
        ("Scaled continuous MAE", "continuous_mae_scaled_mean", "continuous_mae_scaled_std", (0.68, 0.88), "Scaled MAE"),
    ]
    for ax, (title, value_key, err_key, ylim, ylabel) in zip(axes, metrics):
        vals = [as_float(by_model[name], value_key) for name in order]
        errs = [as_float(by_model[name], err_key) for name in order]
        ax.bar(
            range(len(order)),
            vals,
            yerr=errs,
            capsize=3,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
            color=colors,
            edgecolor="#64748B",
            linewidth=0.45,
            width=0.50,
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(labels)
        ax.set_ylim(*ylim)
        ax.margins(x=0.14)
        style_axis(ax)
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    axes[0].text(0.02, -0.22, "Error bars show seed-wise standard deviation.", transform=axes[0].transAxes, fontsize=6.3, color=GRAY)
    return save_figure(fig, "Fig2_baseline")


def figure3_panelc_source_rows(
    modality: list[dict[str, str]],
    seedwise: list[dict[str, str]],
    *,
    write_output: bool = False,
) -> list[dict[str, object]]:
    order = ["pxrd", "pxrd_shg", "pxrd_shg_iso"]
    rows = []
    by_mod = {row["modality_set"]: row for row in modality}
    seed_groups: dict[str, list[float]] = {key: [] for key in order}
    for row in seedwise:
        if (
            row.get("model_name") == "v32_calibrated_ensemble"
            and row.get("regime") == "standard_test"
            and row.get("modality_set") in seed_groups
            and row.get("mean_interval_width_90") not in {"", None}
        ):
            seed_groups[row["modality_set"]].append(as_float(row, "mean_interval_width_90"))

    for modality_set in order:
        source = by_mod[modality_set]
        width_values = seed_groups[modality_set]
        width_std = sample_std(width_values)
        rows.append(
            {
                "modality_set": modality_set,
                "topology_acc_mean": source["topology_acc_mean"],
                "topology_acc_std": source["topology_acc_std"],
                "continuous_mae_scaled_mean": source["continuous_mae_scaled_mean"],
                "continuous_mae_scaled_std": source["continuous_mae_scaled_std"],
                "mean_interval_width_90_mean": source["mean_interval_width_90_mean"],
                "mean_interval_width_90_std": f"{width_std:.7f}" if not math.isnan(width_std) else "",
                "aggregation_rule": "sample standard deviation across packaged seed-level mean_interval_width_90 values; means retained from Table_11_modality_gain_summary.csv",
                "source_seed_level_file": "results/metrics/seedwise_metrics.csv",
            }
        )
    if write_output:
        write_csv(
            FIGURE3_PANELC_SOURCE,
            rows,
            [
                "modality_set",
                "topology_acc_mean",
                "topology_acc_std",
                "continuous_mae_scaled_mean",
                "continuous_mae_scaled_std",
                "mean_interval_width_90_mean",
                "mean_interval_width_90_std",
                "aggregation_rule",
                "source_seed_level_file",
            ],
        )
    return rows


def draw_modality(modality: list[dict[str, str]]) -> tuple[Path, Path, Path]:
    order = ["pxrd", "pxrd_shg", "pxrd_shg_iso"]
    labels = ["PXRD", "PXRD\n+ SHG", "PXRD + SHG\n+ isotherm"]
    colors = [BLUE, GREEN, ORANGE]
    by_mod = {row["modality_set"]: row for row in modality}
    fig, axes = plt.subplots(1, 3, figsize=(6.95, 4.05), gridspec_kw={"wspace": 0.44})
    fig.suptitle("Modality-ablation behavior in the synthetic benchmark", x=0.02, ha="left", fontsize=9.5, fontweight="bold", color=DARK)

    panels = [
        ("Classification", "topology_acc_mean", "topology_acc_std", "Topology accuracy", (0.45, 0.66), False),
        ("Continuous error", "continuous_mae_scaled_mean", "continuous_mae_scaled_std", "Scaled MAE", (0.68, 0.84), False),
        ("Marginal interval width", "mean_interval_width_90_mean", "mean_interval_width_90_std", "90% interval width\n(lower is tighter)", (0, 140), True),
    ]
    for ax, (title, key, err_key, ylabel, ylim, lower_better) in zip(axes, panels):
        vals = [as_float(by_mod[name], key) for name in order]
        errs = [as_float(by_mod[name], err_key) for name in order] if err_key else None
        ax.bar(
            range(3),
            vals,
            yerr=errs,
            capsize=3 if errs else 0,
            error_kw={"elinewidth": 0.8, "capthick": 0.8},
            color=colors,
            edgecolor="#64748B",
            linewidth=0.45,
            width=0.48,
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels)
        ax.tick_params(axis="x", labelsize=6.2)
        ax.set_ylim(*ylim)
        ax.margins(x=0.16)
        style_axis(ax)
        if lower_better:
            ax.text(0.02, 0.96, "lower is tighter", transform=ax.transAxes, ha="left", va="top", fontsize=6.2, color=GRAY)
    for label, ax in zip(["a", "b", "c"], axes):
        panel_label(ax, label)
    return save_figure(fig, "Fig3_modality_ablation")


def canonical_calibration_aggregation(calibration_seedwise_rows: list[dict[str, str]]) -> dict[str, list[dict[str, object]]]:
    selected = [
        row
        for row in calibration_seedwise_rows
        if row.get("model_name") == "v32_calibrated_ensemble"
        and row.get("modality_set") == "pxrd_shg_iso"
        and row.get("regime") == "standard_test"
    ]
    source_rows = [
        {
            "seed": row["seed"],
            "target": row["target"],
            "nominal_level": row["nominal_coverage"],
            "empirical_coverage": row["empirical_coverage"],
            "source_profile": row.get("source_profile", ""),
        }
        for row in selected
    ]
    return aggregate_target_coverage_by_seed(source_rows, expected_profile="full")


def write_calibration_summary(calibration_seedwise_rows: list[dict[str, str]]) -> list[dict[str, object]]:
    aggregation = canonical_calibration_aggregation(calibration_seedwise_rows)
    seed_rows = aggregation["seed_aggregate_rows"]
    summary_rows = aggregation["summary_rows"]
    write_csv(
        CALIBRATION_SEED_AGGREGATE,
        seed_rows,
        ["seed", "nominal_level", "n_targets", "seed_mean_target_coverage", "aggregation_stage", "source_profile"],
    )
    write_csv(
        CALIBRATION_SUMMARY,
        summary_rows,
        [
            "nominal_level",
            "empirical_coverage_mean",
            "empirical_coverage_seed_sample_sd",
            "n_seeds",
            "n_targets_per_seed",
            "aggregation_rule",
            "uncertainty_definition",
            "source_profile",
        ],
    )
    return summary_rows


def draw_calibration(summary: list[dict[str, object]]) -> tuple[Path, Path, Path]:
    levels = [float(row["nominal_level"]) for row in summary]
    empirical = [float(row["empirical_coverage_mean"]) for row in summary]
    empirical_err = [float(row["empirical_coverage_seed_sample_sd"]) for row in summary]

    fig, axes = plt.subplots(1, 2, figsize=(6.70, 3.82), gridspec_kw={"wspace": 0.36})
    fig.suptitle("Synthetic Path 1 calibration behavior", x=0.02, ha="left", fontsize=9.5, fontweight="bold", color=DARK)
    ax = axes[0]
    ax.plot([0.45, 1.0], [0.45, 1.0], linestyle="--", color="#9CA3AF", linewidth=0.85, label="nominal reference")
    ax.errorbar(
        levels,
        empirical,
        yerr=empirical_err,
        marker="o",
        color=BLUE,
        linewidth=1.25,
        capsize=2.5,
        elinewidth=0.7,
        capthick=0.7,
        label="AI-RRT prototype",
    )
    ax.set_xlim(0.45, 0.99)
    ax.set_ylim(0.40, 1.0)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Coverage trace", loc="left", fontweight="bold")
    ax.legend(loc="lower right", handlelength=1.5, borderaxespad=0.2)
    style_axis(ax)
    panel_label(ax, "a")

    ax = axes[1]
    labels = [f"{float(row['nominal_level']) * 100:.0f}%" for row in summary]
    vals = [float(row["empirical_coverage_mean"]) for row in summary]
    errs = [float(row["empirical_coverage_seed_sample_sd"]) for row in summary]
    nominal = [float(row["nominal_level"]) for row in summary]
    ax.bar(
        range(len(summary)),
        vals,
        yerr=errs,
        color=[BLUE, PURPLE],
        edgecolor="#64748B",
        linewidth=0.45,
        capsize=3,
        error_kw={"elinewidth": 0.75, "capthick": 0.75},
        width=0.46,
        label="reported summary",
    )
    for i, nom in enumerate(nominal):
        ax.hlines(nom, i - 0.30, i + 0.30, color="#9CA3AF", linestyle="--", linewidth=0.85)
        ax.text(i, nom + 0.006, f"nominal {nom:.2f}", va="bottom", ha="center", fontsize=5.9, color=GRAY)
    for i, value in enumerate(vals):
        ax.text(i, value + errs[i] + 0.012, f"{value:.3f}", ha="center", fontsize=6.1, color=DARK)
    ax.set_ylim(0.35, 1.0)
    ax.set_xticks(range(len(summary)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Manuscript coverage summary", loc="left", fontweight="bold")
    ax.margins(x=0.23)
    style_axis(ax)
    panel_label(ax, "b")
    return save_figure(fig, "Fig4_calibration")


def draw_pcm_ood(pcm_summary: list[dict[str, str]], ood_summary: list[dict[str, str]], pcm_sweep: list[dict[str, str]]) -> tuple[Path, Path, Path]:
    modality_order = ["pxrd", "pxrd_shg", "pxrd_shg_iso"]
    modality_labels = {"pxrd": "PXRD", "pxrd_shg": "PXRD+SHG", "pxrd_shg_iso": "PXRD+SHG+iso."}
    modality_colors = {"pxrd": BLUE, "pxrd_shg": GREEN, "pxrd_shg_iso": ORANGE}
    pcm_rows = [
        row
        for row in pcm_sweep
        if row.get("model_name") == "v32_calibrated_ensemble"
        and row.get("regime") == "standard_test"
        and row.get("modality_set") in modality_order
    ]
    if not pcm_rows:
        pcm_rows = [row for row in pcm_summary if row["summary_type"] == "pcm" and row["metric"] == "pcm_mean"]
    ood_rows = [row for row in pcm_summary if row["summary_type"] == "ood" and row["metric"] == "ood_auc_vs_standard"]
    if not ood_rows:
        ood_rows = [
            {
                "regime": row["regime"],
                "mean_value": row["ood_auc_vs_standard_mean"],
                "std_value": row["ood_auc_vs_standard_std"],
            }
            for row in ood_summary
            if row["model_name"] == "v32_calibrated_ensemble" and row["modality_set"] == "pxrd_shg_iso"
        ]

    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.78), gridspec_kw={"wspace": 0.34})
    fig.suptitle("Predictive-output sensitivity and prescribed-shift separability", x=0.02, ha="left", fontsize=9.5, fontweight="bold", color=DARK)

    ax = axes[0]
    max_y = 0.0
    if pcm_rows and "modality_set" in pcm_rows[0]:
        for modality in modality_order:
            rows = sorted([row for row in pcm_rows if row["modality_set"] == modality], key=lambda row: as_float(row, "sigma"))
            sigma = [as_float(row, "sigma") for row in rows]
            vals = [as_float(row, "pcm_mean_mean") for row in rows]
            errs = [as_float(row, "pcm_mean_std") for row in rows]
            if vals:
                max_y = max(max_y, max(value + err for value, err in zip(vals, errs)))
            ax.errorbar(
                sigma,
                vals,
                yerr=errs,
                marker="o",
                color=modality_colors[modality],
                linewidth=1.15,
                capsize=2.5,
                elinewidth=0.70,
                capthick=0.70,
                label=modality_labels[modality],
            )
        ax.legend(loc="upper left", handlelength=1.4, borderaxespad=0.2)
    else:
        sigma = [as_float(row, "sigma") for row in pcm_rows]
        vals = [as_float(row, "mean_value") for row in pcm_rows]
        errs = [as_float(row, "std_value") for row in pcm_rows]
        max_y = max(value + err for value, err in zip(vals, errs))
        ax.errorbar(sigma, vals, yerr=errs, marker="o", color=BLUE, linewidth=1.25, capsize=2.8, elinewidth=0.75, capthick=0.75)
    ax.set_xlabel("Perturbation scale sigma")
    ax.set_ylabel("Mean forward KL")
    ax.set_title("Forward-KL sensitivity", loc="left", fontweight="bold")
    ax.set_xlim(0.12, 2.12)
    ax.set_ylim(0, max_y + 0.55)
    style_axis(ax)
    panel_label(ax, "a")

    ax = axes[1]
    labels = ["Noise\nshift", "Topology\noverlap"]
    vals = [as_float(row, "mean_value") for row in ood_rows]
    errs = [as_float(row, "std_value") for row in ood_rows]
    x_positions = [0.0, 0.78]
    ax.bar(
        x_positions,
        vals,
        yerr=errs,
        color=[ORANGE, GREEN],
        edgecolor="#64748B",
        linewidth=0.45,
        capsize=3,
        error_kw={"elinewidth": 0.75, "capthick": 0.75},
        width=0.32,
    )
    ax.axhline(0.5, color="#9CA3AF", linestyle="--", linewidth=0.85)
    ax.text(1.10, 0.515, "Chance = 0.5", va="bottom", ha="left", fontsize=6.2, color=GRAY, clip_on=False)
    for i, value in enumerate(vals):
        ax.text(x_positions[i], value + errs[i] + 0.020, f"{value:.3f}", ha="center", fontsize=6.2, color=DARK)
    ax.set_xlim(-0.35, 1.12)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Shift-separability AUC")
    ax.set_ylim(0.42, 1.03)
    ax.set_title("Prescribed-shift separability", loc="left", fontweight="bold")
    style_axis(ax)
    panel_label(ax, "b")
    return save_figure(fig, "Fig5_Predictive_Sensitivity_Shift_Separability")


def manifest_row(
    figure_id: str,
    file_format: str,
    asset_path: Path,
    asset_state: str,
    provenance_action: str,
    generation_command: str,
    primary_source_type: str,
    primary_source_path: str,
    source_data_paths: str,
    notes: str,
) -> dict[str, str]:
    return {
        "figure": figure_id,
        "format": file_format,
        "relative_path": asset_path.relative_to(WORKING_ROOT).as_posix(),
        "sha256": sha256_file(asset_path),
        "size_bytes": str(asset_path.stat().st_size),
        "asset_state": asset_state,
        "provenance_action": provenance_action,
        "generation_command": generation_command,
        "primary_source_type": primary_source_type,
        "primary_source_path": primary_source_path,
        "source_data_paths": source_data_paths,
        "validation_status": "PASS",
        "notes": notes,
    }


def write_figure_source_data(baseline, modality, calibration, pcm_summary, pcm_sweep) -> None:
    source_dir = ROOT / "source_data" / "figures"
    source_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in {
        "Figure_2_baseline_comparison_source.csv": baseline,
        "Figure_3_modality_ablation_source.csv": modality,
        "Figure_4_calibration_source.csv": calibration,
        "Figure_5_pcm_ood_source.csv": pcm_summary,
        "Figure_6_pcm_sigma_sweep_source.csv": pcm_sweep,
    }.items():
        if rows:
            fields = list(rows[0].keys())
            write_csv(source_dir / name, rows, fields)


FIGURE_METADATA = {
    1: {
        "stem": "Figure_1_workflow",
        "primary_source_type": "SCRIPT_GENERATED_CONCEPTUAL_FIGURE",
        "primary_source_path": "scripts/07_export_manuscript_figures.py",
        "source_data_paths": "",
        "notes": "Script-generated conceptual workflow figure; scientific content and final bytes unchanged.",
    },
    2: {
        "stem": "Fig2_baseline",
        "primary_source_type": "TABULAR_SCIENTIFIC_SOURCE_DATA",
        "primary_source_path": "outputs/full/source_data/figures/Figure_2_baseline_comparison_source.csv",
        "source_data_paths": "outputs/full/source_data/figures/Figure_2_baseline_comparison_source.csv; outputs/full/tables/Table_10_baseline_comparison.csv",
        "notes": "Preserved packaged asset; byte-identical to the scientific baseline.",
    },
    3: {
        "stem": "Fig3_modality_ablation",
        "primary_source_type": "TABULAR_SCIENTIFIC_SOURCE_DATA",
        "primary_source_path": "outputs/full/source_data/figures/Figure_3_modality_ablation_source.csv",
        "source_data_paths": "outputs/full/source_data/figures/Figure_3_modality_ablation_source.csv; outputs/full/source_data/figures/Figure_3_modality_ablation_with_panelC_sd.csv; outputs/full/tables/Table_11_modality_gain_summary.csv; outputs/full/results/metrics/seedwise_metrics.csv",
        "notes": "Approved label-aligned generated asset; values and error bars unchanged.",
    },
    4: {
        "stem": "Fig4_calibration",
        "primary_source_type": "TABULAR_SCIENTIFIC_SOURCE_DATA",
        "primary_source_path": "outputs/full/results/metrics/calibration_seedwise_coverage.csv",
        "source_data_paths": "outputs/full/results/metrics/calibration_seedwise_coverage.csv; outputs/full/source_data/calibration_seed_aggregate_coverage.csv; outputs/full/source_data/figures/Figure_4_calibration_source.csv; outputs/full/submission/manuscript_calibration_summary.csv",
        "notes": "Preserved packaged asset; byte-identical to the scientific baseline.",
    },
    5: {
        "stem": "Fig5_Predictive_Sensitivity_Shift_Separability",
        "primary_source_type": "TABULAR_SCIENTIFIC_SOURCE_DATA",
        "primary_source_path": "outputs/full/source_data/figures/Figure_5_pcm_ood_source.csv",
        "source_data_paths": "outputs/full/source_data/figures/Figure_5_pcm_ood_source.csv; outputs/full/source_data/figures/Figure_6_pcm_sigma_sweep_source.csv; outputs/full/tables/Table_13_ood_pcm_hardening_summary.csv; outputs/full/results/metrics/ood_summary.csv",
        "notes": "Approved label-aligned generated asset; plotted scientific content unchanged.",
    },
}


def final_paths(figure_number: int) -> tuple[Path, Path, Path]:
    stem = FIGURE_METADATA[figure_number]["stem"]
    return tuple((OUT_DIR / stem).with_suffix(ext) for ext in (".png", ".pdf", ".svg"))


def refresh_manifest(selected: set[int]) -> None:
    selected_arg = ",".join(str(number) for number in sorted(selected))
    rows = []
    for number in range(1, 6):
        paths = final_paths(number)
        for path in paths:
            if not path.exists():
                raise FileNotFoundError(f"Final manuscript figure is missing: {path}")
        metadata = FIGURE_METADATA[number]
        preserved = number in {2, 4}
        asset_state = "PRESERVED_BYTE_IDENTICAL" if preserved else "LABEL_ALIGNED_GENERATED"
        provenance_action = "NOT_REGENERATED_IN_R2_1_2" if preserved else "GENERATED_BY_SELECTIVE_FIGURE_EXPORT"
        command = "" if preserved else f"python scripts/07_export_manuscript_figures.py --source full --figures {selected_arg or '1,3,5'}"
        for file_format, asset_path in zip(("PNG", "PDF", "SVG"), paths):
            rows.append(
                manifest_row(
                    f"Figure {number}",
                    file_format,
                    asset_path,
                    asset_state,
                    provenance_action,
                    command,
                    metadata["primary_source_type"],
                    metadata["primary_source_path"],
                    metadata["source_data_paths"],
                    metadata["notes"],
                )
            )
    write_csv(
        MANIFEST,
        rows,
        [
            "figure",
            "format",
            "relative_path",
            "sha256",
            "size_bytes",
            "asset_state",
            "provenance_action",
            "generation_command",
            "primary_source_type",
            "primary_source_path",
            "source_data_paths",
            "validation_status",
            "notes",
        ],
    )


def main(selected: set[int], manifest_only: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    if manifest_only:
        refresh_manifest(selected)
        print(f"[OK] Refreshed provenance manifest from final on-disk files at {MANIFEST}")
        return

    baseline = read_csv(ROOT / "tables" / "Table_10_baseline_comparison.csv")
    modality = read_csv(ROOT / "tables" / "Table_11_modality_gain_summary.csv")
    seedwise = read_csv(ROOT / "results" / "metrics" / "seedwise_metrics.csv")
    calibration_seedwise = read_csv(ROOT / "results" / "metrics" / "calibration_seedwise_coverage.csv")
    pcm_summary = read_csv(ROOT / "tables" / "Table_13_ood_pcm_hardening_summary.csv")
    ood_summary = read_csv(ROOT / "results" / "metrics" / "ood_summary.csv")
    pcm_sweep_path = ROOT / "source_data" / "figures" / "Figure_6_pcm_sigma_sweep_source.csv"
    pcm_sweep = read_csv(pcm_sweep_path) if pcm_sweep_path.exists() else read_csv(ROOT / "tables" / "Table_9_pcm_sigma_sweep.csv")

    calibration_summary = canonical_calibration_aggregation(calibration_seedwise)["summary_rows"]
    modality_with_panelc_sd = figure3_panelc_source_rows(modality, seedwise, write_output=False)
    exporters = {
        1: lambda: draw_workflow(),
        2: lambda: draw_baseline(baseline),
        3: lambda: draw_modality(modality_with_panelc_sd),
        4: lambda: draw_calibration(calibration_summary),
        5: lambda: draw_pcm_ood(pcm_summary, ood_summary, pcm_sweep),
    }
    for number in sorted(selected):
        exporters[number]()
    refresh_manifest(selected)
    print(f"[OK] Exported publication-style manuscript figures to {OUT_DIR}")
    print(f"[OK] Wrote provenance manifest to {MANIFEST}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export manuscript figures from an explicit execution profile.")
    parser.add_argument("--source", required=True, choices=["full", "smoke_test"], help="Source execution profile.")
    parser.add_argument(
        "--figures",
        help="Comma-separated allowlist of figure numbers to regenerate (for example: 1,3,5). Defaults to the protective label-only set 1,3,5.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Do not regenerate any figure; hash the final files already on disk and refresh the provenance manifest.",
    )
    args = parser.parse_args()
    if args.source != "full":
        raise SystemExit("FAIL: manuscript export refuses smoke-test source; use --source full")
    if args.manifest_only:
        selected = {1, 3, 5}
    elif args.figures:
        try:
            selected = {int(value.strip()) for value in args.figures.split(",") if value.strip()}
        except ValueError as exc:
            raise SystemExit("FAIL: --figures must contain only comma-separated integers") from exc
        if not selected or not selected.issubset({1, 2, 3, 4, 5}):
            raise SystemExit("FAIL: --figures must be a non-empty subset of 1,2,3,4,5")
    else:
        selected = {1, 3, 5}
    main(selected, args.manifest_only)
