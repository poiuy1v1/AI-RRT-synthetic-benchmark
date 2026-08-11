# Data dictionary

## Core entities

- `seed`: integer realization identifier, 0 through 9 in the full benchmark.
- `sample_id`: deterministic sample identifier within a regime and seed.
- `topology`: synthetic topology label (`fcu`, `pcu`, `dia`, or `sql`).
- `topology_id`: integer encoding of the topology label.
- `ambiguity_group`: broad synthetic topology grouping.
- `regime`: `standard`, `noise_shift`, or `topology_overlap` for generated data; evaluation rows also use `standard_test`, `noise_shift`, and `topology_overlap`.
- `split`: `train`, `calibration`, `standard_test`, `noise_shift`, or `topology_overlap`.

## Continuous targets

The latent targets are `a`, `b`, `c`, `pore_diameter`, `surface_area`, and `defect_fraction`. Train-derived means and sample standard deviations are recorded in `outputs/full/source_data/train_target_scales_by_seed.csv`.

## Proxy-token modalities

- `pxrd_peak_pos_0` through `pxrd_peak_pos_7`: synthetic peak positions.
- `pxrd_peak_int_0` through `pxrd_peak_int_7`: synthetic peak intensities.
- `shg_scalar`, `shg_binary`: synthetic second-harmonic proxy tokens.
- `iso_uptake_0` through `iso_uptake_9`: synthetic isotherm-like uptake tokens.

The modality sets are `pxrd`, `pxrd_shg`, and `pxrd_shg_iso`. Proxy tokens are generated from synthetic reference latents with controlled perturbations.

## Metrics and evidence

Metric CSVs distinguish model, modality, regime, target, nominal coverage, empirical coverage, interval width, topology accuracy, continuous error, the legacy PCM response field (predictive-output forward-KL sensitivity), and generator-specific prescribed-shift separability scoring. Seedwise files retain per-seed evidence; aggregate files describe the prescribed across-seed summaries. Calibration factors and target-scale application receipts are retained in `outputs/full/source_data/`.
