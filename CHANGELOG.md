# Changelog

All notable changes to Agrista (AgriStatistica) are documented in this file.

## [1.2.0] - 2026-12-13

### Added
- Classical published agronomic benchmark datasets bundled offline in `benchmarks/datasets/`: Yates (1935) Rothamsted Oats Split-Plot, Beall (1942) OrchardSprays 8x8 Latin Square, and Immer, Hayes & Powers (1934) Minnesota Barley Multi-Environment Trial.
- Reproducible manuscript case-study runner (`benchmarks/paper_case_studies.py`) generating `benchmarks/case_studies_summary.json`.
- 12th independent numerical reference check (`Latin Square ANOVA` on Beall 1942) in `benchmarks/verify_reference.py`, with distinct classical datasets for Split-Plot, RCBD, Latin Square, and AMMI.
- International English documentation (`README.md`, `docs/METHODS.md`, `CHANGELOG.md`), localized English GUI screenshots (`docs/screenshots/`), and Turkish companion `README.tr.md`.
- Complete author/ORCID metadata and `[project.urls]` in `pyproject.toml` and `CITATION.cff`.

### Changed
- Localized Matplotlib chart titles inside `ChartPanel` when running in English (`EN`) UI mode.
- Aligned `requires-python` to `>=3.10` and removed internal planning archives (`docs/superpowers/`).

## [1.1.1] - 2026-12-13

### Fixed
- GUI registry adapters: `zaman_serisi_deg` choices, `runs_test` cut-point handling, `bootstrap` statistic callables, and list/string support in `_kolonlar`.
- Exact tied-score threshold collapsing in `roc_curve` for order-invariant Mann-Whitney U AUC.
- Preserved histograms, correlation heatmap, and KPI table when `target` is supplied to `build_dashboard`.
- Hardened `transform.compute` expression evaluation against `@` scope injection and `__` dunder attributes; fixed `replace_missing` numeric dtype detection for Pandas 3 `StringDtype`.
- Completed English (`EN`) translation for all 165 `Param.label` entries and `QMessageBox` dialogs.
- Replaced `~np.isnan` with `np.isfinite` in core parametric/ROC/Cox tests; delegated `FieldTrialAnalyzer.Duncan_test` to `posthoc_duncan`; added step-halving and `converged` flag to `cox_regression`; isolated `twostep_cluster` RNG via `default_rng`; enforced `http`/`https` scheme validation in `updater.fetch_latest`.
- Passed frozen `stats.norm(loc=mu, scale=sd).cdf` to `stats.kstest` for SciPy 1.18 compatibility.
- Added MIT `LICENSE`, `CITATION.cff`, and `tests/test_audit_hardening.py` (including live execution of all 107/107 GUI registry adapters).

## [1.1.0] - 2026-12-13

### Added
- Click-to-Code Provenance (`agrista.gui.provenance`): session graph tracking with SHA-256 checksums and one-click export to standalone `reproduce.py` + `provenance.json`.
- Automatic Assumption Guardrails (`agrista.analysis.assumptions`): Shapiro-Wilk normality and Levene/Breusch-Pagan homoscedasticity checks with bilingual (`TR`/`EN`) nonparametric recommendations.
- Bilingual (`TR`/`EN`) desktop GUI switcher (`agrista.gui.i18n`).
- Reference numerical verification suite (`benchmarks/verify_reference.py`).

## [1.0.0] - 2026-12-13

### Added
- Full PySide6 desktop GUI with 8 menus, 107 registered tools, 16-chart interactive panel, 6 built-in agricultural datasets, Undo support, and Light/Dark themes.
- Two-stratum Split-Plot ANOVA & layout generator, pure-NumPy/SciPy Ordinary Kriging + variogram fitting, and Half-Normal MLE + Battese-Coelli Stochastic Frontier Analysis (SFA).
- Lightweight `PySide6-Essentials` packaging and automated macOS `.dmg` + Windows `Setup.exe` GitHub Releases.

## [0.4.0] - 2026-08-06

### Added
- Initial desktop GUI prototype, interactive 21-category CLI, core statistical parity modules, and agricultural sub-discipline modules.
