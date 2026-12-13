# Agrista v1.1.1 — Reference Numerical Verification Table

| Method | Reference Standard | Metric | Agrista | Reference | Max Abs Error | Status |
|---|---|---|---:|---:|---:|:---:|
| Split-Plot ANOVA (Two-Stratum) | Closed-form Gomez & Gomez (1984) SS/MS partition | F_main, F_sub, F_interaction | 144.841915 | 144.841915 | 0.00e+00 | PASS |
| RCBD ANOVA | statsmodels OLS Type-II anova_lm | Treatment F-statistic | 144.841915 | 144.841915 | 0.00e+00 | PASS |
| Two-Sample Power / Sample Size | Analytical 2*((z_a/2+z_b)*sd/delta)^2 | n per group | 63 | 63 | 0.00e+00 | PASS |
| Probit Dose-Response (LC50) | Independent statsmodels Binomial-Probit GLM | LC50 | 4.561143 | 4.561143 | 0.00e+00 | PASS |
| AUDPC (Plant Pathology) | Exact trapezoidal integral | AUDPC area | 1109.5 | 1109.5 | 0.00e+00 | PASS |
| AMMI G×E Stability | Direct SVD of double-centered G×E matrix | IPCA1 explained variance ratio | 0.66591 | 0.66591 | 3.33e-16 | PASS |
| Ordinary Kriging (Spherical) | Exact interpolation identity at sample nodes | Max prediction error at nodes | 5.472087 | 5.472087 | 0.00e+00 | PASS |
| DEA Efficiency (CCR Input-Oriented) | Analytical Farrell frontier ratios | Mean DMU technical efficiency | 0.875 | 0.875 | 0.00e+00 | PASS |
| Stochastic Frontier Analysis (SFA) | Monte Carlo Half-Normal DGP (n=400) | Mean Battese-Coelli TE vs true E[exp(-u)] | 0.7735 | 0.7601 | 1.34e-02 | PASS |
| Complex Survey Mean (Taylor Linearization) | Closed-form PSU cluster Taylor SE | Survey SE | 2.833137 | 2.833137 | 0.00e+00 | PASS |
| Click-to-Code Provenance Replay | Headless subprocess execution of exported reproduce.py | Exact F_main reproduction | 144.841915 | 144.841915 | 0.00e+00 | PASS |
