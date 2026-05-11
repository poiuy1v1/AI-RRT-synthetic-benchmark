# Methods insert for v32

In this synthetic Path 1 benchmark, reference latents are known by construction. Proxy phenotype tokens are generated as `x = G(z) + epsilon` from topology, cell, pore, surface, and defect descriptors.

The v32 package adds quick/full runtime modes, random and centroid baselines, and a calibrated Gaussian-plus-ridge ensemble posterior surrogate. Evaluation includes topology accuracy, continuous latent error, empirical interval coverage, calibration error, interval width, modality ablation, PCM, and synthetic shifted-regime OOD behavior.

Path 2 remains a proxy-token stress-test pathway.
