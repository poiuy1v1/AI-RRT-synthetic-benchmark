# Method summary

AI-RRT frames inverse characterization as posterior-style inference from multimodal phenotype tokens to latent reticular genotype hypotheses. This release implements the synthetic Path 1 benchmark only. Reference latents are known by construction, and proxy tokens are generated from explicit simulator rules with noise.

The v32 benchmark runner includes random-prior and nearest-centroid baselines, a calibrated Gaussian-plus-ridge ensemble surrogate, modality-ablation summaries, calibration-error reporting, PCM perturbation response and synthetic domain-shift stress tests.
