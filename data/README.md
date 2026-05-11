# Data folder

This folder stores the synthetic benchmark data and manifests used by the AI-RRT release package.

## Subfolders

- `data/manifests/`: split manifests, seed metadata, and dataset-index tables used to reproduce train, calibration, test, and shifted-regime evaluations.
- `data/processed/`: generated synthetic Path 1 proxy-token data and reference latent tables used by the benchmark pipeline.
- `data/raw/`: reserved for raw inputs if present. Proprietary or copyrighted PDFs and figures should not be stored here unless permissions allow redistribution.

## Scientific boundary

Path 1 data are synthetic/proxy benchmark data with reference latents known by construction. Path 2 is represented only through manifest/template fields unless source permissions allow redistribution. No external measurement evidence is claimed by this release package.
