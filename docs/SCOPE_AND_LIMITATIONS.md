# Scope and limitations

This package covers a synthetic Path 1 benchmark with proxy-token observations and known-by-construction reference latents. It is designed to test reproducible predictive evaluation, targetwise continuous variance calibration, modality ablation, predictive-output forward-KL sensitivity, and generator-specific prescribed-shift separability.

The results do not establish external measurement validity, laboratory performance, clinical or industrial suitability, or generalization to real observations. Prescribed-shift scores are generator-specific stress-test quantities. The predictive ensemble produces topology probabilities and targetwise-calibrated continuous predictive marginals; topology probabilities are not calibrated, and the independence-factorized outputs do not constitute a chemically constrained joint Bayesian posterior or coherent genotype model.

The full benchmark is the only manuscript-eligible computational profile. The smoke-test uses reduced sample counts and is execution verification only.
