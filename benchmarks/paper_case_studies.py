"""Reproducible Agronomic Case Studies for the Agrista Manuscript.

Runs three end-to-end agricultural case studies on classical published field
datasets bundled in `benchmarks/datasets/`:
  1. Yates (1935) Rothamsted Oats Split-Plot ANOVA + Assumption Guardrail
     + Click-to-Code Provenance export & headless replay.
  2. Beall (1942) OrchardSprays 8x8 Latin Square demonstrating Automatic
     Assumption Guardrail detection of non-normality, followed by log
     transformation and Kruskal-Wallis nonparametric verification.
  3. Immer, Hayes & Powers (1934) Minnesota Barley Multi-Environment Trial
     (5 varieties x 12 site-year environments): RCBD + AMMI GxE stability.

Outputs structured results to `benchmarks/case_studies_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from agrista import __version__
from agrista.analysis import anova_one_way, kruskal_wallis
from agrista.analysis.assumptions import check_parametric_assumptions
from agrista.experimental import FieldTrialAnalyzer, latin_square_anova, split_plot_anova
from agrista.genetics import ammi_analysis
from agrista.gui.provenance import SessionProvenance
from agrista.transform import compute


DATA_DIR = Path(__file__).resolve().parent / "datasets"


def run_case_study_1_yates_split_plot() -> dict:
    csv_path = DATA_DIR / "yates_1935_oats.csv"
    df = pd.read_csv(csv_path)
    params = {"yanit": "Y", "blok": "B", "ana_parsel": "V", "alt_parsel": "N"}
    guard = check_parametric_assumptions("split_plot", df, params, lang="en")
    res = split_plot_anova(df, "Y", "B", "V", "N")

    prov = SessionProvenance()
    prov.record_load_file(str(csv_path), df)
    prov.record_analysis("split_plot", "Split-Plot ANOVA", params)

    with tempfile.TemporaryDirectory() as tmp:
        bundle = prov.export_bundle(tmp)
        proc = subprocess.run(
            [sys.executable, bundle["script_path"]],
            capture_output=True,
            text=True,
            check=True,
        )
        f_sub = res["anova_table"]["sub_plot"]["f_statistic"]
        replay_exact = f"{f_sub:.6g}" in proc.stdout
        manifest = json.loads(Path(bundle["manifest_path"]).read_text(encoding="utf-8"))

    return {
        "dataset": "Yates (1935) Rothamsted Oats (n=72, 6 blocks x 3 varieties x 4 N rates)",
        "assumption_guardrail": guard,
        "anova_table": res["anova_table"],
        "provenance": {
            "active_steps": manifest["step_count"],
            "sha256": manifest["data_source"]["sha256"],
            "headless_replay_verified": replay_exact,
        },
    }


def run_case_study_2_beall_guardrail() -> dict:
    df = pd.read_csv(DATA_DIR / "beall_1942_orchardsprays.csv")
    ls_raw = latin_square_anova(df, "decrease", "rowpos", "colpos", "treatment")
    guard_raw = check_parametric_assumptions(
        "anova_tukey", df, {"yanit": "decrease", "grup": "treatment"}, lang="en",
    )

    df_log = compute(df, "log_decrease", "log(decrease)")
    ls_log = latin_square_anova(df_log, "log_decrease", "rowpos", "colpos", "treatment")
    guard_log = check_parametric_assumptions(
        "anova_tukey", df_log, {"yanit": "log_decrease", "grup": "treatment"}, lang="en",
    )

    groups = [g["decrease"].to_numpy(dtype=float) for _, g in df.groupby("treatment")]
    kw = kruskal_wallis(*groups)
    oneway_raw = anova_one_way(*groups)

    return {
        "dataset": "Beall (1942) OrchardSprays 8x8 Latin Square (n=64, 8 treatments)",
        "raw": {
            "latin_square_f": ls_raw["treatment_effect"]["f_statistic"],
            "latin_square_p": ls_raw["treatment_effect"]["p_value"],
            "oneway_f": oneway_raw["f_statistic"],
            "assumption_guardrail": guard_raw,
        },
        "log_transformed": {
            "latin_square_f": ls_log["treatment_effect"]["f_statistic"],
            "latin_square_p": ls_log["treatment_effect"]["p_value"],
            "assumption_guardrail": guard_log,
        },
        "nonparametric_alternative": {
            "kruskal_wallis_h": kw["h_statistic"],
            "p_value": kw["p_value"],
            "eta_squared_h": kw["eta_squared_h"],
        },
    }


def run_case_study_3_immer_barley_met() -> dict:
    raw = pd.read_csv(DATA_DIR / "immer_1934_barley.csv")
    rcbd_1931 = FieldTrialAnalyzer(raw).rcbd_analysis("Y1", "Var", "Loc")
    duncan_1931 = FieldTrialAnalyzer(raw).Duncan_test("Y1", "Var")

    met = pd.concat([
        raw[["Loc", "Var", "Y1"]].rename(columns={"Y1": "Yield"}).assign(Env=lambda d: d["Loc"] + "_1931"),
        raw[["Loc", "Var", "Y2"]].rename(columns={"Y2": "Yield"}).assign(Env=lambda d: d["Loc"] + "_1932"),
    ], ignore_index=True)
    ammi = ammi_analysis(met, "Var", "Env", "Yield", n_ipca=2)

    return {
        "dataset": "Immer, Hayes & Powers (1934) Minnesota Barley (5 varieties x 12 site-years, n=60)",
        "rcbd_1931": {
            "f_statistic": rcbd_1931["f_statistic"],
            "p_value": rcbd_1931["p_value"],
            "df_treatment": rcbd_1931["degrees_of_freedom_treatment"],
            "df_residual": rcbd_1931["degrees_of_freedom_residual"],
            "duncan_groups": duncan_1931["group_labels"],
            "sorted_means": duncan_1931["sorted_means"],
        },
        "ammi_5x12": {
            "grand_mean": float(met["Yield"].mean()),
            "ipca1_pct": float(ammi["ipca_explained_variance"]["IPCA1"] * 100.0),
            "ipca2_pct": float(ammi["ipca_explained_variance"]["IPCA2"] * 100.0),
            "ipca1_plus_2_pct": float(
                (ammi["ipca_explained_variance"]["IPCA1"] + ammi["ipca_explained_variance"]["IPCA2"]) * 100.0
            ),
            "anova": ammi["anova"],
            "genotype_scores": ammi["genotype_scores"],
        },
    }


def run_all_case_studies(out_dir: str | Path | None = None) -> dict:
    summary = {
        "agrista_version": __version__,
        "case_study_1_yates_split_plot": run_case_study_1_yates_split_plot(),
        "case_study_2_beall_guardrail": run_case_study_2_beall_guardrail(),
        "case_study_3_immer_barley_met": run_case_study_3_immer_barley_met(),
    }
    if out_dir is not None:
        out_path = Path(out_dir) / "case_studies_summary.json"
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=lambda x: float(x) if isinstance(x, np.floating) else x),
            encoding="utf-8",
        )
    return summary


if __name__ == "__main__":
    res = run_all_case_studies(Path(__file__).resolve().parent)
    c1 = res["case_study_1_yates_split_plot"]
    c2 = res["case_study_2_beall_guardrail"]
    c3 = res["case_study_3_immer_barley_met"]
    print(f"Case 1 (Yates Split-Plot): F_main={c1['anova_table']['main_plot']['f_statistic']:.4f}, "
          f"F_sub={c1['anova_table']['sub_plot']['f_statistic']:.4f}, "
          f"guardrail={c1['assumption_guardrail']['status']}, "
          f"replay={c1['provenance']['headless_replay_verified']}")
    print(f"Case 2 (Beall Guardrail): raw={c2['raw']['assumption_guardrail']['status']} "
          f"(SW p={c2['raw']['assumption_guardrail']['normality']['p_value']:.5f}) -> "
          f"log={c2['log_transformed']['assumption_guardrail']['status']} "
          f"(SW p={c2['log_transformed']['assumption_guardrail']['normality']['p_value']:.4f}), "
          f"KW H={c2['nonparametric_alternative']['kruskal_wallis_h']:.3f}")
    print(f"Case 3 (Immer Barley MET): RCBD F={c3['rcbd_1931']['f_statistic']:.4f} "
          f"(p={c3['rcbd_1931']['p_value']:.4f}), "
          f"AMMI IPCA1+2={c3['ammi_5x12']['ipca1_plus_2_pct']:.2f}%")
