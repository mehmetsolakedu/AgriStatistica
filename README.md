# Agrista (AgriStatistica)

[![CI](https://github.com/mehmetsolakedu/AgriStatistica/actions/workflows/ci.yml/badge.svg)](https://github.com/mehmetsolakedu/AgriStatistica/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/mehmetsolakedu/AgriStatistica)](https://github.com/mehmetsolakedu/AgriStatistica/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159626.svg)](https://doi.org/10.5281/zenodo.25159626)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)

> **[Türkçe README (README.tr.md)](README.tr.md)**

**Agrista** (Python package `agrista`, desktop executable `agrista-gui`, hosted in the `AgriStatistica` repository) is an open-source, offline-first statistical software platform for agricultural sciences. It unifies **107 registered statistical, experimental-design, geostatistical, plant-protection, breeding, and agricultural-economics procedures** across a **Python API**, an **interactive CLI**, and a **bilingual (`EN`/`TR`) PySide6 desktop GUI** with standalone macOS (`.dmg`) and Windows (`Setup.exe`) installers.

## Key Scientific Capabilities

- **Click-to-Code Provenance (`agrista.gui.provenance`):** Every interactive GUI workflow (dataset loading with SHA-256 checksums, transformations, statistical analyses, and charts) is tracked in a session graph and exported with one click as a standalone, GUI-free `reproduce.py` script alongside a `provenance.json` software-environment manifest.
- **Automatic Assumption Guardrails (`agrista.analysis.assumptions`):** Parametric tests and field-trial ANOVA routines automatically evaluate residual normality (Shapiro-Wilk) and variance homogeneity (Levene / Breusch-Pagan), surfacing diagnostic status and localized (`EN`/`TR`) recommendations for nonparametric or transformation alternatives directly above the primary output.
- **Comprehensive Agricultural Scope (107 GUI Tools across 8 Agricultural Sub-Disciplines):**
  - **Experimental Design & Field Trials (`agrista.experimental`):** RCBD, Latin Square, multi-factor factorial, two-stratum **Split-Plot ANOVA** (main-plot error $E_a$ and sub-plot error $E_b$), randomization layout generation, two-sample power & sample size.
  - **Plant Protection (`agrista.protection`):** AUDPC, epidemic curve fitting (logistic/monomolecular), Probit dose-response ($LC_{50}$), log-logistic dose-response ($GR_{50}$), Abbott's efficacy.
  - **Field Crops & Plant Breeding (`agrista.genetics`):** Path coefficient analysis, **AMMI** stability, **GGE** biplot, Finlay-Wilkinson stability, genotype clustering, Mahalanobis $D^2$.
  - **Soil Science (`agrista.spatial`):** Empirical semivariograms, theoretical variogram fitting (spherical/exponential/gaussian), IDW, pure-NumPy/SciPy **Ordinary Kriging**.
  - **Agricultural Economics (`agrista.economics`):** DEA (CCR/BCC), **Stochastic Frontier Analysis** (Half-Normal MLE + Battese-Coelli efficiency), technology-adoption logit/probit, partial budgeting.
  - **Animal Science, Horticulture & Machinery (`agrista.animal`, `agrista.sensory`, `agrista.engineering`):** REML linear mixed models, Wood's lactation curve, hedonic & sensory panel ANOVA, Kendall's $W$, RSM optimization, Taguchi $S/N$ ratios.
  - **Core Statistics, Modeling & Surveys (`agrista.analysis`, `agrista.models`, `agrista.survey`, `agrista.survival`, `agrista.forecasting`):** T-tests, ANOVA + Tukey/Duncan, GLM, GEE, GLMM, nonparametric tests, PCA/Factor/Discriminant/TwoStep clustering, Kaplan-Meier/Cox PH, ARIMA/Holt-Winters, ROC/AUC, bootstrap CI, Taylor-linearized complex survey estimation.

## Desktop Interface Preview

| Two-Stratum Split-Plot ANOVA + Assumption Guardrail (Yates 1935 Oats) | Interactive Publication Charts (`yayin` theme) |
|---|---|
| ![Agrista EN Split-Plot Guardrail](docs/screenshots/gui_en_splitplot_guardrail.png) | ![Agrista EN Charts Panel](docs/screenshots/gui_en_charts_panel.png) |

| Dark Mode — Automatic Non-Normality Warning on Raw Beall (1942) OrchardSprays |
|---|
| ![Agrista EN Dark Mode Guardrail Warning](docs/screenshots/gui_en_dark_guardrail_warning.png) |

## Installation

### 1. Standalone Desktop Installers (No Python Required)
Download the latest prebuilt installers from **[GitHub Releases](https://github.com/mehmetsolakedu/AgriStatistica/releases/latest)**:
- **macOS:** `Agrista-1.2.0-macOS.dmg`
- **Windows:** `Agrista-1.2.0-Setup.exe`

### 2. Python Installation (API, CLI, and Desktop GUI)
```bash
# Core library + interactive CLI
pip install "git+https://github.com/mehmetsolakedu/AgriStatistica.git@v1.2.0"

# Including the lightweight PySide6-Essentials desktop GUI
pip install "agrista[gui] @ git+https://github.com/mehmetsolakedu/AgriStatistica.git@v1.2.0"

# Local development and full test suite
git clone https://github.com/mehmetsolakedu/AgriStatistica.git
cd AgriStatistica
pip install -e ".[gui-dev,dev]"
```

Launch the desktop application or interactive CLI:
```bash
agrista-gui   # Desktop GUI (switch EN / TR under View -> Language)
agrista       # Interactive terminal menu
```

## Quickstart (Python API & Reproducible Provenance)

```python
import pandas as pd
from agrista.experimental import split_plot_anova
from agrista.analysis.assumptions import check_parametric_assumptions
from agrista.gui.provenance import SessionProvenance

df = pd.read_csv("benchmarks/datasets/yates_1935_oats.csv")

# 1. Automatic Assumption Guardrail
guard = check_parametric_assumptions(
    "split_plot", df,
    {"yanit": "Y", "blok": "B", "ana_parsel": "V", "alt_parsel": "N"},
    lang="en",
)
print(guard["status"], guard["recommendation"])

# 2. Two-Stratum Split-Plot ANOVA (matches Yates 1935 / R aov exactly)
res = split_plot_anova(df, "Y", "B", "V", "N")
print("Whole-plot Variety F:", round(res["anova_table"]["main_plot"]["f_statistic"], 4))
print("Sub-plot Nitrogen F :", round(res["anova_table"]["sub_plot"]["f_statistic"], 4))

# 3. Export standalone headless reproducibility bundle (reproduce.py + provenance.json)
prov = SessionProvenance()
prov.record_load_file("benchmarks/datasets/yates_1935_oats.csv", df)
prov.record_analysis(
    "split_plot", "Split-Plot ANOVA",
    {"yanit": "Y", "blok": "B", "ana_parsel": "V", "alt_parsel": "N"},
)
prov.export_bundle("repro_bundle/")
```

## Numerical Verification & Manuscript Case Studies

All 12 reference numerical benchmarks (grounded in classical agronomic experiments by Yates 1935, Immer et al. 1934, and Beall 1942, plus analytical derivations and independent `statsmodels`/`SciPy` checks) and 3 end-to-end agricultural case studies run completely offline:

```bash
python benchmarks/verify_reference.py      # 12/12 reference numerical checks
python benchmarks/paper_case_studies.py    # 3 classical agronomic case studies
pytest tests/ -q                           # 638 unit, GUI, and 107-adapter live tests
```

See the full numerical comparison table in [benchmarks/verification_table.md](benchmarks/verification_table.md) and the complete method catalog in [docs/METHODS.md](docs/METHODS.md).

## Citation

If you use Agrista in academic work, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{solak2026agrista,
  author       = {Solak, Mehmet},
  title        = {{Agrista (AgriStatistica): Reproducible Offline Desktop and Python Statistical Toolkit for Agricultural Sciences}},
  version      = {1.2.0},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25159626},
  url          = {https://doi.org/10.5281/zenodo.25159626},
  license      = {MIT}
}
```

## License

Released under the [MIT License](LICENSE).
