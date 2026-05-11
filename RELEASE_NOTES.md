# Release notes

Version: 1.0.0-alpha
Date: 2026-05-10

## v37 cleanup purpose

This release repository was refreshed during v37 release-final cleanup before GitHub/Zenodo upload. The cleanup is mechanical: it does not change benchmark conclusions or manuscript claims.

## Included benchmark outputs

- Synthetic Path 1 data and split manifests.
- Baseline comparison, modality-ablation, calibration, PCM, and synthetic OOD summaries.
- Posterior-like sample examples.
- Figures, tables, and source-data exports.

## Reproduction commands

```bash
python scripts/run_all.py --quick
python scripts/run_all.py --full
```

## Known limitations

This is a synthetic/proxy benchmark release. Reference latents are known by construction in Path 1. Path 2 remains a proxy-token stress-test pathway. No external measurement evidence is claimed.

## Human actions still required

- GitHub URL
- Zenodo DOI
- final author list
- final reference verification
- final repository upload
