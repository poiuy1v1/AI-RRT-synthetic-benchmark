# Canonical implementation

## Entry points

- Smoke-test: `python scripts/run_all.py --smoke-test`
- Full benchmark: `python scripts/run_all.py --full`
- Approved label-only manuscript figures: `python scripts/07_export_manuscript_figures.py --source full --figures 1,3,5`
- Final-state provenance refresh: `python scripts/07_export_manuscript_figures.py --source full --manifest-only`

## Implementation

The canonical scientific pipeline is the script-based implementation in `scripts/run_all.py`. It generates synthetic reference latents, proxy tokens, train/calibration/test splits, topology probabilities, targetwise continuous variance calibration outputs, modality comparisons, predictive-output forward-KL sensitivity summaries, generator-specific prescribed-shift class-distance scores, tables, and provenance records. Machine-facing `pcm` identifiers are retained as legacy compatibility names for predictive-output forward-KL sensitivity. The predictive ensemble pairs diagonal Gaussian class modeling for topology with ridge regression for continuous targets. It produces targetwise Gaussian predictive marginals within an independence-factorized predictive distribution; continuous variances are calibrated targetwise, topology probabilities are not calibrated, and the implementation is not a joint Bayesian posterior.

The smoke-test is an execution-verification profile and is not manuscript evidence. The full profile uses seeds 0-9 and is the sole manuscript benchmark. `scripts/07_export_manuscript_figures.py` requires an explicit allowlist before it writes figure files. In the packaged figure set, Figures 1, 3 and 5 are the approved label-only outputs, while Figures 2 and 4 are preserved byte-identically. The manifest-only mode hashes the final PNG/PDF/SVG directory and does not enter a plotting or scientific-source write path.

The historical alternative source tree under `src/airrt` is excluded from the public release candidate because it is not imported or executed by the canonical pipeline. The non-functional stage stubs are also excluded; `scripts/run_all.py` is the single pipeline orchestrator.

Reference latents are synthetic and known by construction. No external measurement validation is claimed.
