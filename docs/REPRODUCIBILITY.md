# Reproducibility

## Environment

The validated environment uses Python 3.12.13 and matplotlib 3.11.0 on Windows x86_64. The direct dependency is pinned in `requirements.txt`; the resolved dependency set is recorded in `requirements-lock.txt`.

## Execution order

Run the aggregation tests from `scripts/test_calibration_aggregation.py`, then run the full benchmark and export the manuscript-facing figures:

```text
python scripts/test_calibration_aggregation.py --source outputs/full/results/metrics/calibration_seedwise_coverage.csv
python scripts/run_all.py --full
python scripts/07_export_manuscript_figures.py --source full --figures 1,3,5
python scripts/07_export_manuscript_figures.py --source full --manifest-only
```

The smoke-test is an isolated execution check:

```text
python scripts/run_all.py --smoke-test
```

It is not eligible for manuscript source data or scientific claims.

## Determinism

Seeds, sample counts, split fractions, calibration rules, modality definitions, and output schemas are stored in `outputs/full/configs/` and `outputs/full/data/manifests/`. The provenance manifest maps manuscript-facing figures to their source data and generator script. In the packaged figure set, the selective command is limited to the approved label-only Figures 1, 3 and 5; Figures 2 and 4 remain byte-identical to the frozen scientific baseline. Refresh the manifest only after the final files are present. Regeneration comparisons should compare CSV values and JSON configuration values exactly; PDF/SVG byte hashes may differ if a renderer writes different metadata, so rendered scientific content and dimensions are compared separately.
