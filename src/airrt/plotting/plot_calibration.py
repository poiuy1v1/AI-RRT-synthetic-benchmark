from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_calibration(calibration_csv: str, outpath: str):
    df = pd.read_csv(calibration_csv)
    agg = df.groupby("nominal_coverage", as_index=False)["empirical_coverage"].mean()
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.plot(agg["nominal_coverage"], agg["empirical_coverage"], marker="o")
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Posterior interval calibration")
    ax.set_xlim(0.45, 1.0)
    ax.set_ylim(0.45, 1.0)
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
