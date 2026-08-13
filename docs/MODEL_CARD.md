# Model card

## Model

The canonical model is a predictive ensemble whose members combine diagonal Gaussian class modeling for topology with ridge-style linear regression for continuous latent targets. Members use deterministic bootstrap and feature-subspace choices from the configured seed. The ensemble defines an independence-factorized predictive distribution: continuous uncertainty combines ensemble variation, residual variation, and targetwise continuous variance calibration estimated on the calibration split, while topology probabilities are not calibrated. It is not a chemically constrained joint Bayesian posterior.

## Intended use

Use this implementation to reproduce the synthetic Path 1 benchmark, inspect targetwise continuous variance calibration and modality behavior, and exercise predictive-output forward-KL sensitivity evaluations (the machine-facing `PCM` identifiers are retained for compatibility) and generator-specific prescribed-shift class-distance separability.

## Out of scope

The model is not validated against external measurements and should not be represented as a deployed measurement-inference system. The reference latents are known by construction. Path 2 is a proposed future evaluation route; it was not executed and provides no present evidence.

## Evaluation

The full profile uses ten seeds, common train-derived target scaling, a common targetwise continuous variance-calibration procedure, class-prior baseline naming, and seed-wise coverage aggregation. Figures 2 and 4 are byte-identical frozen assets. Figures 1, 3 and 5 underwent label-only regeneration; their plotted values, source data, metrics, model outputs and scientific conclusions are unchanged.
