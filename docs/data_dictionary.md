# Data dictionary

## `data/interim/path1_latents.csv`

Description: Synthetic Path 1 latent genotype table for the quick-mode reference seed. Key columns include `sample_id`, `seed`, `topology_id`, `topology`, `a`, `b`, `c`, `pore_diameter`, `surface_area`, `defect_fraction`, `regime` and `split`. Units are proxy units unless specified by the generator. Supports benchmark metrics and posterior examples.

## `data/processed/path1_synthetic_tokens.csv`

Description: Synthetic Path 1 proxy-token array generated as `x = G(z) + epsilon`. Key columns include latent descriptors plus `pxrd_peak_pos_*`, `pxrd_peak_int_*`, `shg_scalar`, `shg_binary` and `iso_uptake_*`. Supports all main benchmark figures and tables.

## `data/manifests/splits*.json`

Description: Train, calibration, standard-test and shifted-regime split manifests. Synthetic Path 1. Supports reproducibility and seed tracking.

## `results/metrics/*.csv`

Description: Metric summaries for baseline comparison, modality gains, calibration error, PCM sigma sweep and synthetic OOD scoring. Synthetic Path 1. Supports Figures 4-7 and Tables 2-13.

## `tables/Table_*.csv`

Description: Manuscript-facing table summaries. These include dataset summary, modality ablation, seed-wise metrics, calibration-width tradeoff, baseline comparison and PCM/OOD summaries.

## `results/posterior_samples/posterior_samples_example_v32.csv`

Description: Posterior-like sample examples for selected synthetic Path 1 cases. Key columns include topology probabilities, sampled continuous latents and reference latent values known by construction.

## `data/manifests/path2_manifest_template.csv`

Description: Path 2 proxy-template manifest. Fields include source identifiers, modality, token type, extraction method and uncertainty notes. Path 2 is a proxy-token stress-test pathway and does not support external evidence claims.

## `source_data/figures/` and `source_data/tables/`

Description: Copied source CSV files or source notes for figure and table reproduction. These files support reviewer inspection of the numerical values used for release figures and tables.
