from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def plot_posterior_examples(model, x_test, y_disc_test, y_cont_test, target_names, outpath: str, case_index: int = 0):
    x = x_test[case_index:case_index+1]
    proba = model.topology_proba(x)[0]
    samples = model.continuous_samples(x)[:, 0, :]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.bar(range(len(proba)), proba, alpha=0.8)
    ax.set_xlabel("Topology class")
    ax.set_ylabel("Posterior probability")
    ax.set_title(f"Topology posterior; true class={int(y_disc_test[case_index])}")
    fig.tight_layout()
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=220)
    plt.close(fig)

    # Continuous example as an additional panel file.
    cont_path = str(outpath).replace(".png", "_continuous.png")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    j = min(3, samples.shape[1] - 1)
    ax.hist(samples[:, j], bins=16, alpha=0.8)
    ax.axvline(y_cont_test[case_index, j], linestyle="--")
    ax.set_xlabel(target_names[j])
    ax.set_ylabel("Posterior sample count")
    ax.set_title("Continuous latent posterior example")
    fig.tight_layout()
    fig.savefig(cont_path, dpi=220)
    plt.close(fig)
