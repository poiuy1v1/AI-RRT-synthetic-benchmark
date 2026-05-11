# Reproducibility guide

## Environment setup

Use either Conda or pip.

```bash
conda env create -f environment.yml
conda activate airrt
```

or

```bash
python -m venv .venv
pip install -r requirements.txt
```

The benchmark runner uses only the Python standard library in the main path.

## Quick run

```bash
python scripts/run_all.py --quick
```

The quick run regenerates the required figures, tables, metric summaries and posterior-sample examples using reduced sample counts and fixed seeds.

## Full run

```bash
python scripts/run_all.py --full
```

The full run uses the larger repeated-seed benchmark. It may take longer on constrained machines.

## Expected generated files

- `figures/Figure_2_path1_pipeline.png`
- `figures/Figure_3_posterior_examples.png`
- `figures/Figure_4_calibration.png`
- `figures/Figure_5_modality_ablation.png`
- `figures/Figure_6_pcm_ood.png`
- `figures/Figure_7_baseline_comparison.png`
- `tables/Table_1_dataset_summary.csv` through `tables/Table_13_ood_pcm_hardening_summary.csv`
- `results/metrics/*.csv`
- `results/posterior_samples/posterior_samples_example_v32.csv`

## Seed policy

The quick run uses a reduced fixed seed set. The full run uses the documented repeated-seed configuration. Split manifests are written under `data/manifests/`.

## Troubleshooting

If `python` is not on PATH, use the platform Python launcher or activate the environment first. If regenerated files differ at byte level, compare CSV values and log metadata rather than image compression bytes.

## Comparing regenerated outputs

Run the quick command, then inspect `tables/`, `results/metrics/` and `run_all_v32_log.txt`. Confirm that required files exist and that the scientific boundary statements remain unchanged.
