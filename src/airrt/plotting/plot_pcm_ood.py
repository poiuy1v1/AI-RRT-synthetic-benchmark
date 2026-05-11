from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_pcm_ood(pcm_csv: str, ood_csv: str, outpath: str):
    pcm = pd.read_csv(pcm_csv)
    ood = pd.read_csv(ood_csv)
    fig, ax = plt.subplots(figsize=(5.5, 4.0))
    ax.errorbar(pcm["sigma"], pcm["pcm_mean"], yerr=pcm["pcm_std"], marker="o", capsize=3)
    auc = float(ood["ood_auc"].iloc[0]) if len(ood) else float("nan")
    ax.set_xlabel("Perturbation scale sigma")
    ax.set_ylabel("PCM mean")
    ax.set_title(f"PCM under token perturbation; OOD AUC={auc:.2f}")
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
