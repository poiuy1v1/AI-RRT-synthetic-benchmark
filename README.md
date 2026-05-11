AI-RRT synthetic benchmark release

This package reproduces the synthetic Path 1 benchmark supporting the AI-RRT manuscript. It contains benchmark code, fixed-seed synthetic data products, figures, tables, posterior-sample examples, source-data exports and reviewer-facing reproducibility documentation.

Scientific boundary

- Synthetic Path 1 benchmark only.
- Reference latents are known by construction.
- Path 2 remains a proxy-token stress-test pathway.
- No external measurement evidence is claimed.

Installation

Conda option:

```bash
conda env create -f environment.yml
conda activate airrt
```

Pip option:

```bash
python -m venv .venv
# Activate the environment using the command appropriate for your shell.
pip install -r requirements.txt
```

Reproduction commands

```bash
python scripts/run_all.py --quick
python scripts/run_all.py --full
```

Expected outputs

- `figures/`: regenerated benchmark figures.
- `tables/`: regenerated CSV summary tables.
- `results/metrics/`: metric summaries and seed-wise outputs.
- `results/posterior_samples/`: posterior-like sample examples.

Typical runtime

The v32 quick-mode log reports approximately 2 seconds on the development machine. Full mode was also tested in the source package and completed quickly on the development machine. Runtime should be recorded on the final release machine before submission.

Folder structure

- `scripts/` contains the reproducibility entry point.
- `src/` contains package modules retained from the benchmark codebase.
- `configs/` contains quick/full configuration files.
- `data/` contains synthetic Path 1 data tables and split manifests.
- `results/` contains metrics, logs and posterior-sample examples.
- `figures/` and `tables/` contain manuscript-facing benchmark outputs.
- `source_data/` contains figure and table source-data copies for review.
- `docs/` contains reproducibility, data dictionary, scope and reviewer guidance.

Citation

Please cite the associated AI-RRT manuscript and cite the archived release DOI once available. The placeholder DOI in `CITATION.cff` must be replaced after Zenodo archival.

License

This release is distributed under the MIT License unless the final authors choose a different license before public release.
