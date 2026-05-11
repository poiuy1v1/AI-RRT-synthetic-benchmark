# Codex run report for v32

Version: v32
Package folder: D:\paper-10-codex\AI-RRT_v37_release_prep_package\AI-RRT_synthetic_benchmark_release
Most recent command mode: quick
Runtime seconds: 2.1

Changed from v31:
- Added quick/full runtime modes.
- Added random-prior and nearest-centroid baselines.
- Replaced the v31 KNN posterior surrogate with a calibrated Gaussian-plus-ridge ensemble.
- Added modality-gain, calibration-error, baseline-comparison, and PCM/OOD hardening tables.
- Regenerated publication-adjacent synthetic benchmark figures.

Key metrics:
- full topology accuracy: 0.552632 +/- 0.0620269
- random baseline topology accuracy: 0.219298 +/- 0.0620269
- full scaled continuous MAE: 0.741283 +/- 0.0350852
- PXRD scaled continuous MAE: 0.786237 +/- 0.0267346

Topology accuracy above random baseline: yes
Full modality improves at least one key metric: yes
Repeated seeds included: yes

Generated figures:
- figures/Figure_2_path1_pipeline.png
- figures/Figure_3_posterior_examples.png
- figures/Figure_4_calibration.png
- figures/Figure_5_modality_ablation.png
- figures/Figure_6_pcm_ood.png
- figures/Figure_4_calibration_error_width.png
- figures/Figure_5_modality_gain.png
- figures/Figure_6_pcm_sigma_sweep.png
- figures/Figure_7_baseline_comparison.png

Generated tables:
- tables/Table_1_dataset_summary.csv
- tables/Table_2_metrics_summary.csv
- tables/Table_3_ablation_summary.csv
- tables/Table_4_path2_pilot_template.csv
- tables/Table_5_seedwise_metrics.csv
- tables/Table_7_shifted_regime_summary.csv
- tables/Table_8_calibration_width_tradeoff.csv
- tables/Table_9_pcm_sigma_sweep.csv
- tables/Table_10_baseline_comparison.csv
- tables/Table_11_modality_gain_summary.csv
- tables/Table_12_calibration_error_summary.csv
- tables/Table_13_ood_pcm_hardening_summary.csv

Generated docs:
- docs/methods_insert_for_v32.md
- docs/figure_captions_for_v32.md
- docs/results_summary_for_v32.md
- docs/data_availability_draft_v32.md
- docs/code_availability_draft_v32.md
- docs/limitations_v32.md
- docs/codex_run_report_v32.md
- docs/v32_to_v33_next_steps.md
- docs/v32_model_description.md
- docs/v32_baseline_description.md
- docs/v32_modality_interpretation.md
- docs/v32_pcm_ood_interpretation.md
- docs/v32_manuscript_readiness_report.md
- docs/v32_runtime_modes.md
