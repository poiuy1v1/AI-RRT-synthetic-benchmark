# Reviewer quickstart

1. Create or activate a Python environment.
2. From this folder, run:

```bash
python scripts/run_all.py --quick
```

3. Check regenerated outputs in `figures/`, `tables/` and `results/metrics/`.
4. Optionally run:

```bash
python scripts/run_all.py --full
```

5. Inspect `tables/Table_10_baseline_comparison.csv`, `tables/Table_11_modality_gain_summary.csv` and `tables/Table_13_ood_pcm_hardening_summary.csv` for the main benchmark behavior.
6. The benchmark supports synthetic Path 1 protocol assessment, calibration behavior, posterior stability and proxy-token stress testing. It does not support an external evidence claim.
