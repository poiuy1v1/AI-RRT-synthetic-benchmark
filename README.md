# AI-RRT synthetic benchmark

This repository contains the reproducible software and frozen synthetic benchmark package associated with software version `v1.0.2-alpha`. It provides deterministic proxy-token generation, topology probabilities, targetwise-calibrated continuous predictive marginals, seedwise evidence, source data, tables, and manuscript-facing figures. Topology probabilities are not calibrated.

The reference latents are known by construction because the benchmark generates them synthetically. The package does not claim external measurement validation, laboratory validation, or performance on an external dataset.

## Canonical implementation

The canonical implementation is the script-based predictive Gaussian/ridge ensemble in `scripts/run_all.py`. The ensemble defines an independence-factorized predictive distribution with topology probabilities and targetwise continuous predictive marginals whose variances are calibrated on held-out cases; it is not a joint Bayesian posterior. The smoke-test entry point is `scripts/run_all.py --smoke-test`; the full benchmark entry point is `scripts/run_all.py --full`. Manuscript-figure export requires an explicit figure allowlist, and the provenance manifest can be refreshed independently from the final files on disk.

## Installation and commands

Use Python 3.12 on the tested Windows x86_64 environment, then install the direct runtime dependency:

```text
python -m pip install -r requirements.txt
```

Exact commands:

```text
python scripts/run_all.py --smoke-test
python scripts/run_all.py --full
python scripts/07_export_manuscript_figures.py --source full --figures 1,3,5
python scripts/07_export_manuscript_figures.py --source full --manifest-only
```

The smoke-test is execution verification only and is not manuscript evidence. The full benchmark uses seeds 0-9, 460 samples per seed, and 120 samples per shifted regime per seed.

The packaged figure set retains Figures 2 and 4 byte-identically from the frozen scientific baseline. Figures 1, 3 and 5 are the approved label-only outputs. The `--manifest-only` mode hashes the final PNG/PDF/SVG files without regenerating a figure or rewriting scientific source data.

## Outputs and aggregation

Full outputs are written under `outputs/full/`. Machine-readable source data are under `outputs/full/source_data/`; metrics are under `outputs/full/results/metrics/`; tables are under `outputs/full/tables/`; manuscript-facing figures are under `outputs/full/submission/manuscript_figures/`.

Figure 4 first computes the mean coverage across the six continuous targets within each seed. It then reports the mean and sample standard deviation with `ddof=1` across the ten seed-level means for each nominal coverage level.

## Status, licence, and citation

This repository contains the reproducible software and frozen synthetic benchmark package associated with software version `v1.0.2-alpha`.

The canonical scientific result mode is `full`; `smoke-test` is provided only for execution validation and is not a manuscript-result mode.

The sole active public package-state record is `STATUS.txt`. The MIT licence is in `LICENSE`. Software citation metadata are provided in `CITATION.cff`. Archival metadata and a version-specific DOI, when available through the configured GitHub-to-Zenodo workflow, should be taken from the corresponding archived release record.
