# v32 model description

The v32 model is a calibrated bootstrap ensemble. Each member fits a diagonal-Gaussian topology model and a ridge-style continuous latent regressor on a random feature subspace and bootstrap sample. Topology probabilities are averaged across members. Continuous predictions combine ensemble mean, residual variance, and between-member variation.

Calibration split residuals rescale posterior-like intervals before coverage and interval-width metrics are reported. The model also returns posterior-like samples and an OOD score from the Gaussian feature-space distance.
