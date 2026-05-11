from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_ablation(ablation_csv: str, outpath: str):
    df = pd.read_csv(ablation_csv)
    x = range(len(df))
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(x, df["posterior_entropy"], marker="o", label="Posterior entropy")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["modality_set"], rotation=25, ha="right")
    ax.set_ylabel("Mean topology posterior entropy")
    ax.set_title("Modality ablation")
    ax.legend(frameon=False)
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
