# Agrista v1.2.0 — Reference Numerical Verification Table

| Method | Reference Standard | Metric | Agrista | Reference | Max Abs Error | Status |
|---|---|---|---:|---:|---:|:---:|
| Split-Plot ANOVA (Two-Stratum) | Yates (1935) Oats (n=72); closed-form SS/MS | F_sub (N) [F_main=1.485340, F_int=0.302824] | 37.685647 | 37.685647 | 0.00e+00 | PASS |
| RCBD ANOVA | Immer et al. (1934) Barley; statsmodels Type-II | Variety F-statistic (df=4,20) | 4.230881 | 4.230881 | 9.77e-15 | PASS |
| Latin Square ANOVA | Beall (1942) OrchardSprays (8x8); statsmodels | Treatment F-statistic (df=7,42) | 21.066701 | 21.066701 | 3.55e-15 | PASS |
| Two-Sample Power / Sample Size | Analytical 2*((z_a/2+z_b)*sd/delta)^2 | n per group | 63 | 63 | 0.00e+00 | PASS |
| Probit Dose-Response (LC50) | Independent statsmodels Binomial-Probit GLM | LC50 | 4.561143 | 4.561143 | 0.00e+00 | PASS |
| AUDPC (Plant Pathology) | Exact trapezoidal integral | AUDPC area | 1109.5 | 1109.5 | 0.00e+00 | PASS |
| AMMI G×E Stability | Immer et al. (1934) 5x12 MET; direct SVD | IPCA1 explained variance ratio | 0.466407 | 0.466407 | 1.67e-16 | PASS |
| Ordinary Kriging (Spherical) | Exact interpolation identity at sample nodes | Prediction at node 0 (max err across 6 nodes) | 5.472087 | 5.472087 | 0.00e+00 | PASS |
| DEA Efficiency (CCR Input-Oriented) | Analytical Farrell frontier ratios | Mean DMU technical efficiency | 0.875 | 0.875 | 0.00e+00 | PASS |
| Stochastic Frontier Analysis (SFA) | Monte Carlo Half-Normal DGP (n=400) | Mean Battese-Coelli TE vs true E[exp(-u)] | 0.7735 | 0.7601 | 1.34e-02 | PASS |
| Complex Survey Mean (Taylor Linearization) | Closed-form PSU cluster Taylor SE | Survey SE | 2.833137 | 2.833137 | 0.00e+00 | PASS |
| Click-to-Code Provenance Replay | Headless subprocess replay of reproduce.py | Exact Yates (1935) F_sub reproduction | 37.685647 | 37.685647 | 0.00e+00 | PASS |
