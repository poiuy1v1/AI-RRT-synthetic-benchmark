from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt


def plot_pipeline(outpath: str):
    steps = ["Latent genotype z", "Proxy simulators G", "Phenotype tokens x", "Posterior surrogate", "Metrics + figures"]
    fig, ax = plt.subplots(figsize=(8.0, 2.2))
    ax.axis("off")
    for i, s in enumerate(steps):
        ax.text(i, 0.5, s, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="black"))
        if i < len(steps) - 1:
            ax.annotate("", xy=(i + 0.65, 0.5), xytext=(i + 0.35, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.5, len(steps) - 0.5)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=220)
    plt.close(fig)
