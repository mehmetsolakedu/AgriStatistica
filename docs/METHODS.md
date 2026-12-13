# Agrista (AgriStatistica) — Methodological & Architectural Reference

Agrista (`agrista` / `agrista-gui`, hosted in the `AgriStatistica` repository) is an open-source, offline-first statistical software platform for agricultural sciences providing a Python API, an interactive command-line interface (`agrista`), and a bilingual (`EN`/`TR`) PySide6 desktop GUI (`agrista-gui`).

## 1. Method Inventory (107 Registered GUI Tools)

| Category | Submodule / Group | Tools | Key Implemented Methods |
|---|---|---:|---|
| **Data Management** | `agrista.data` | 7 | Dataset inspection, sort cases, drop missing rows, duplicate identification, grouped aggregation, case weighting, split file |
| **Transformations** | `agrista.transform` | 7 | Sandboxed `compute` expression evaluator, recode & automatic recode, equal-width/quantile binning, rank cases, missing-value imputation, time-series transforms (`lag`, `difference`, `seasonal_difference`, `moving_average`) |
| **Descriptive Statistics** | `agrista.analysis` | 6 | Summary statistics, frequency tables, crosstabs with Pearson chi-square, ratio statistics, Shapiro-Wilk/D'Agostino normality tests, Levene homogeneity test |
| **Compare Means & GLM** | `agrista.analysis` | 8 | One-sample, independent (Student/Welch), and paired t-tests; one-way ANOVA + Tukey HSD; Duncan Multiple Range Test (studentized range); grouped means reports; GLM Univariate (Type I/II/III SS + partial $\eta^2$); repeated-measures GLM |
| **Nonparametric Tests** | `agrista.analysis` | 7 | Mann-Whitney U, Kruskal-Wallis H, Wilcoxon signed-rank, Friedman test, one-sample Kolmogorov-Smirnov, Wald-Wolfowitz runs test, exact binomial test |
| **Correlation & Scale** | `agrista.analysis` | 4 | Pearson/Spearman correlation matrices, partial correlation, variable/case distance matrices, Cronbach's alpha reliability |
| **Regression & Mixed Models** | `agrista.analysis`, `agrista.models` | 7 | Simple/multiple OLS, WLS, multinomial logistic regression, ordinal logistic regression, Generalized Estimating Equations (GEE), Generalized Linear Mixed Models (GLMM) |
| **Classification & Dimension Reduction** | `agrista.analysis` | 8 | Factor analysis (Varimax), PCA, correspondence analysis, MDS, linear discriminant analysis, k-NN, BIC-selected TwoStep clustering, K-Means |
| **Time Series & Survival** | `agrista.forecasting`, `agrista.survival` | 8 | Simple exponential smoothing, Holt-Winters, seasonal decomposition, ARIMA, Kaplan-Meier, log-rank test, life tables, Cox Proportional Hazards (Breslow with step-halving) |
| **Quality, ROC, Bootstrap & Reports** | `agrista.quality`, `agrista.analysis`, `agrista.marketing` | 11 | $\bar{X}$-R charts, Pareto analysis, process capability ($C_p/C_{pk}$), exact tied-score ROC/AUC, percentile bootstrap CI, Poisson loglinear models, custom tables, multiple-response frequencies, case summaries, RFM & prospect scoring |
| **Complex Survey Estimation** | `agrista.survey` | 3 | Taylor-series linearized survey mean/total, survey ratio, and cluster-robust survey logistic regression (PSU, strata, weights, FPC) |
| **Experimental Design & Field Trials** | `agrista.experimental` | 6 | RCBD ANOVA, Latin Square ANOVA, multi-factor factorial ANOVA, two-stratum **Split-Plot ANOVA** (main-plot error $E_a$ and sub-plot error $E_b$), split-plot randomization layout generator, two-sample statistical power & sample size |
| **Plant Protection** | `agrista.protection` | 5 | AUDPC (trapezoidal integration), logistic/monomolecular epidemic curve fitting, Probit dose-response ($LC_{50}$), log-logistic dose-response ($GR_{50}$), Abbott's corrected efficacy |
| **Field Crops & Plant Breeding** | `agrista.genetics` | 6 | Path coefficient analysis, **AMMI** stability analysis, **GGE** biplot decomposition, Finlay-Wilkinson & Eberhart-Russell stability, hierarchical genotype clustering, Mahalanobis $D^2$ |
| **Horticulture (Sensory)** | `agrista.sensory` | 3 | Hedonic sensory summary + Friedman test, two-way sensory panel ANOVA, Kendall's $W$ concordance |
| **Animal Science** | `agrista.animal` | 3 | Linear mixed models (REML), Wood's incomplete gamma lactation curve, lactation yield summary |
| **Agricultural Machinery (Engineering)** | `agrista.engineering` | 2 | Response Surface Methodology (RSM) quadratic optimization, Taguchi signal-to-noise ($S/N$) analysis |
| **Soil Science (Geostatistics)** | `agrista.spatial` | 2 | Empirical semivariogram + theoretical model fitting (spherical, exponential, gaussian), pure-NumPy/SciPy **Ordinary Kriging** interpolation |
| **Agricultural Economics** | `agrista.economics` | 4 | Data Envelopment Analysis (CCR & BCC), **Stochastic Frontier Analysis** (Half-Normal MLE + Battese-Coelli technical efficiency), technology adoption logit/probit, partial budgeting |

## 2. Reproducibility & Statistical Rigor Architecture

### Click-to-Code Provenance (`agrista.gui.provenance`)
Interactive GUI analyses frequently suffer from irreproducibility because menu clicks leave no executable audit trail. Agrista records every data-loading step (with SHA-256 dataset checksums), data transformation, statistical analysis, and visualization in a structured `SessionProvenance` graph. Exporting a reproducibility bundle creates:
- `reproduce.py`: a standalone, GUI-free Python script replaying all active (non-undone) steps deterministically via `agrista.gui.registry.run_spec`.
- `provenance.json`: a JSON manifest storing package versions (`agrista`, `python`, `numpy`, `pandas`, `scipy`, `statsmodels`), platform details, dataset hashes, and step parameters.

### Automatic Assumption Guardrails (`agrista.analysis.assumptions`)
Whenever a user executes a parametric procedure in the GUI (`one_sample_t`, `independent_t`, `paired_t`, `anova_tukey`, `duncan`, `rcbd_anova`, `factorial`, `split_plot`, `simple_reg`, `multiple_reg`), Agrista automatically runs model-appropriate residual diagnostics:
- **Normality:** Shapiro-Wilk test ($W$, $p$) on within-group or model residuals (with D'Agostino-Pearson fallback for $n > 5000$).
- **Homogeneity of variance / homoscedasticity:** Levene's test across treatment groups or Breusch-Pagan test on regression residuals.
- **Actionable guidance:** Diagnostic status and localized (`EN`/`TR`) recommendations for nonparametric or robust alternatives (e.g., Mann-Whitney U, Kruskal-Wallis, Friedman, Wilcoxon, WLS/robust SE) are displayed directly above the primary result.

## 3. Numerical Verification

Run the independent verification suite:

```bash
python benchmarks/verify_reference.py
```

Outputs are written to [`benchmarks/verification_table.md`](../benchmarks/verification_table.md) and [`benchmarks/verification_results.json`](../benchmarks/verification_results.json).
