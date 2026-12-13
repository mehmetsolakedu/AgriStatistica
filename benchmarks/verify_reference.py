"""Agrista Referans Sayısal Doğrulama Paketi (v1.1).

Agrista'nın çekirdek tarımsal istatistik ve tekrarlanabilirlik modüllerini
bağımsız analitik formüller, ders kitabı örnekleri ve SciPy/statsmodels
referans uygulamalarıyla sayısal olarak karşılaştırır; makale ve denetim
için `benchmarks/verification_results.json` ve `verification_table.md` üretir.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from agrista import __version__
from agrista.economics import dea_efficiency, stochastic_frontier
from agrista.experimental import ExperimentalDesign, FieldTrialAnalyzer, split_plot_anova
from agrista.genetics import ammi_analysis
from agrista.gui.provenance import SessionProvenance
from agrista.gui.sample_datasets import bolunmus_parsel_verisi
from agrista.protection import audpc, probit_dose_response
from agrista.spatial import ordinary_kriging
from agrista.survey import survey_design, svy_mean


def _check_split_plot() -> dict:
    # Gomez & Gomez (1984) yapısına eşdeğer dengeli 4 blok × 3 ana × 3 alt parsel
    df = bolunmus_parsel_verisi(seed=77)
    res = split_plot_anova(df, "verim", "blok", "sulama", "cesit")
    tbl = res["anova_table"]

    # Bağımsız doğrudan kareler toplamı ayrıştırması
    y = df["verim"].to_numpy(dtype=float)
    gm = y.mean()
    ss_tot = float(np.sum((y - gm) ** 2))
    r, a, b = 4, 3, 3
    ss_r = float(a * b * np.sum((df.groupby("blok")["verim"].mean() - gm) ** 2))
    ss_a = float(r * b * np.sum((df.groupby("sulama")["verim"].mean() - gm) ** 2))
    ss_wp = float(b * np.sum((df.groupby(["blok", "sulama"])["verim"].mean() - gm) ** 2))
    ss_ea = ss_wp - ss_r - ss_a
    ss_b = float(r * a * np.sum((df.groupby("cesit")["verim"].mean() - gm) ** 2))
    ss_ab = float(r * np.sum((df.groupby(["sulama", "cesit"])["verim"].mean() - gm) ** 2) - ss_a - ss_b)
    ss_eb = ss_tot - ss_wp - ss_b - ss_ab

    ref_f_main = (ss_a / (a - 1)) / (ss_ea / ((r - 1) * (a - 1)))
    ref_f_sub = (ss_b / (b - 1)) / (ss_eb / (a * (r - 1) * (b - 1)))
    ref_f_int = (ss_ab / ((a - 1) * (b - 1))) / (ss_eb / (a * (r - 1) * (b - 1)))

    diff = max(
        abs(tbl["main_plot"]["f_statistic"] - ref_f_main),
        abs(tbl["sub_plot"]["f_statistic"] - ref_f_sub),
        abs(tbl["interaction"]["f_statistic"] - ref_f_int),
    )
    return {
        "method": "Split-Plot ANOVA (Two-Stratum)",
        "reference": "Closed-form Gomez & Gomez (1984) SS/MS partition",
        "metric": "F_main, F_sub, F_interaction",
        "agrista_value": round(tbl["main_plot"]["f_statistic"], 6),
        "reference_value": round(ref_f_main, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-9,
        "passed": bool(diff < 1e-9),
    }


def _check_rcbd() -> dict:
    df = bolunmus_parsel_verisi(seed=77).groupby(["blok", "sulama"], as_index=False)["verim"].mean()
    res = FieldTrialAnalyzer(df).rcbd_analysis("verim", "sulama", "blok")
    ols = smf.ols("verim ~ C(sulama) + C(blok)", data=df).fit()
    an = sm.stats.anova_lm(ols, typ=2)
    ref_f = float(an.loc["C(sulama)", "F"])
    diff = abs(res["f_statistic"] - ref_f)
    return {
        "method": "RCBD ANOVA",
        "reference": "statsmodels OLS Type-II anova_lm",
        "metric": "Treatment F-statistic",
        "agrista_value": round(res["f_statistic"], 6),
        "reference_value": round(ref_f, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-8,
        "passed": bool(diff < 1e-8),
    }


def _check_sample_size() -> dict:
    res = ExperimentalDesign.sample_size_calculation(mean_diff=1.0, std_dev=2.0, alpha=0.05, power=0.80)
    z_a = stats.norm.ppf(0.975)
    z_b = stats.norm.ppf(0.80)
    ref_n = int(np.ceil(2.0 * ((z_a + z_b) * 2.0 / 1.0) ** 2))
    diff = abs(res["n_per_group"] - ref_n)
    return {
        "method": "Two-Sample Power / Sample Size",
        "reference": "Analytical 2*((z_a/2+z_b)*sd/delta)^2",
        "metric": "n per group",
        "agrista_value": res["n_per_group"],
        "reference_value": ref_n,
        "max_abs_error": float(diff),
        "tolerance": 0.0,
        "passed": bool(diff == 0),
    }


def _check_probit() -> dict:
    dose = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    dead = np.array([3, 10, 22, 36, 45, 49])
    total = np.array([50, 50, 50, 50, 50, 50])
    res = probit_dose_response(dose, dead, total, log_dose=True)

    X = sm.add_constant(np.log10(dose))
    endog = np.column_stack([dead, total - dead])
    glm = sm.GLM(endog, X, family=sm.families.Binomial(link=sm.families.links.Probit())).fit()
    ref_lc50 = float(10.0 ** (-glm.params[0] / glm.params[1]))
    diff = abs(res["lc50"] - ref_lc50)
    return {
        "method": "Probit Dose-Response (LC50)",
        "reference": "Independent statsmodels Binomial-Probit GLM",
        "metric": "LC50",
        "agrista_value": round(res["lc50"], 6),
        "reference_value": round(ref_lc50, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-6,
        "passed": bool(diff < 1e-6),
    }


def _check_audpc() -> dict:
    t = np.array([0.0, 7.0, 14.0, 21.0, 28.0])
    sev = np.array([2.0, 12.0, 35.0, 68.0, 85.0])
    res = audpc(t, sev)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    ref = float(trapz(sev, t))
    diff = abs(res["audpc"] - ref)
    return {
        "method": "AUDPC (Plant Pathology)",
        "reference": "Exact trapezoidal integral",
        "metric": "AUDPC area",
        "agrista_value": round(res["audpc"], 6),
        "reference_value": round(ref, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-9,
        "passed": bool(diff < 1e-9),
    }


def _check_ammi() -> dict:
    rng = np.random.default_rng(33)
    rows = []
    for g in ("G1", "G2", "G3", "G4", "G5"):
        for e in ("E1", "E2", "E3", "E4"):
            rows.append({"g": g, "e": e, "y": float(rng.normal(5.0, 1.0))})
    df = pd.DataFrame(rows)
    res = ammi_analysis(df, "g", "e", "y", n_ipca=2)

    piv = df.pivot(index="g", columns="e", values="y").to_numpy(dtype=float)
    ge = piv - piv.mean(axis=1, keepdims=True) - piv.mean(axis=0, keepdims=True) + piv.mean()
    s = np.linalg.svd(ge, compute_uv=False)
    ref_ratio1 = float(s[0] ** 2 / np.sum(s ** 2))
    agr_ratio1 = float(res["ipca_explained_variance"]["IPCA1"])
    diff = abs(agr_ratio1 - ref_ratio1)
    return {
        "method": "AMMI G×E Stability",
        "reference": "Direct SVD of double-centered G×E matrix",
        "metric": "IPCA1 explained variance ratio",
        "agrista_value": round(agr_ratio1, 6),
        "reference_value": round(ref_ratio1, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-6,
        "passed": bool(diff < 1e-6),
    }


def _check_kriging() -> dict:
    rng = np.random.default_rng(88)
    kx = rng.uniform(0, 100, 25)
    ky = rng.uniform(0, 100, 25)
    kv = 6.0 + 0.015 * kx - 0.01 * ky
    res = ordinary_kriging(
        kx, ky, kv, kx[:6], ky[:6],
        model="spherical",
        variogram_params={"nugget": 0.0, "partial_sill": 0.5, "range": 50.0},
        grid=False,
    )
    diff = float(np.max(np.abs(res["predictions"] - kv[:6])))
    return {
        "method": "Ordinary Kriging (Spherical)",
        "reference": "Exact interpolation identity at sample nodes",
        "metric": "Max prediction error at nodes",
        "agrista_value": round(float(res["predictions"][0]), 6),
        "reference_value": round(float(kv[0]), 6),
        "max_abs_error": diff,
        "tolerance": 1e-6,
        "passed": bool(diff < 1e-6),
    }


def _check_dea() -> dict:
    # Kanonik 4-DMU CCR örneği (1 çıktı = 1, 2 girdi):
    # A=(2,5) etkin, B=(4,2) etkin, C=(4,4) -> 0.5*A+0.5*B=(3,3.5) -> theta_C = 0.875?
    # Daha yalın kapalı çözüm: 1 girdi, 1 çıktı -> theta_i = (y_i/x_i) / max(y/x)
    inp = pd.DataFrame({"x": [2.0, 4.0, 5.0, 8.0]}, index=["F1", "F2", "F3", "F4"])
    out = pd.DataFrame({"y": [4.0, 6.0, 10.0, 12.0]}, index=["F1", "F2", "F3", "F4"])
    res = dea_efficiency(inp, out, model="CCR")
    ratios = out["y"].to_numpy() / inp["x"].to_numpy()
    ref_eff = ratios / ratios.max()  # [1.0, 0.75, 1.0, 0.75]
    agr_eff = np.array([res["efficiencies"][k] for k in inp.index])
    diff = float(np.max(np.abs(agr_eff - ref_eff)))
    return {
        "method": "DEA Efficiency (CCR Input-Oriented)",
        "reference": "Analytical Farrell frontier ratios",
        "metric": "Mean DMU technical efficiency",
        "agrista_value": round(float(res["mean_efficiency"]), 6),
        "reference_value": round(float(ref_eff.mean()), 6),
        "max_abs_error": diff,
        "tolerance": 1e-6,
        "passed": bool(diff < 1e-6),
    }


def _check_sfa() -> dict:
    rng = np.random.default_rng(101)
    n = 400
    x1 = rng.uniform(2, 20, n)
    x2 = rng.uniform(5, 40, n)
    v = rng.normal(0, 0.08, n)
    u = np.abs(rng.normal(0, 0.35, n))
    y = np.exp(1.0 + 0.45 * np.log(x1) + 0.50 * np.log(x2) + v - u)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    res = stochastic_frontier(df, "y", ["x1", "x2"], log_transform=True)
    true_mean_te = float(np.mean(np.exp(-u)))
    diff = abs(res["mean_efficiency"] - true_mean_te)
    return {
        "method": "Stochastic Frontier Analysis (SFA)",
        "reference": "Monte Carlo Half-Normal DGP (n=400)",
        "metric": "Mean Battese-Coelli TE vs true E[exp(-u)]",
        "agrista_value": round(res["mean_efficiency"], 4),
        "reference_value": round(true_mean_te, 4),
        "max_abs_error": float(diff),
        "tolerance": 0.04,
        "passed": bool(diff < 0.04),
    }


def _check_survey_taylor() -> dict:
    df = pd.DataFrame({
        "psu": ["P1", "P1", "P2", "P2", "P3", "P3", "P4", "P4"],
        "w": [2.0, 2.0, 3.0, 3.0, 2.0, 2.0, 3.0, 3.0],
        "y": [10.0, 14.0, 20.0, 24.0, 12.0, 16.0, 22.0, 26.0],
    })
    des = survey_design(df, weight_col="w", id_col="psu")
    res = svy_mean(des, "y")

    # Elle Taylor doğrusallaştırma: z_i = w_i * (y_i - y_bar) / sum(w), V = n/(n-1) * sum((Z_c - Z_bar)^2)
    w = df["w"].to_numpy()
    y = df["y"].to_numpy()
    ybar = float(np.sum(w * y) / np.sum(w))
    df["z"] = w * (y - ybar) / np.sum(w)
    zc = df.groupby("psu")["z"].sum().to_numpy()
    n_c = len(zc)
    ref_se = float(np.sqrt(n_c / (n_c - 1) * np.sum((zc - zc.mean()) ** 2)))
    diff = max(abs(res["estimate"] - ybar), abs(res["std_err"] - ref_se))
    return {
        "method": "Complex Survey Mean (Taylor Linearization)",
        "reference": "Closed-form PSU cluster Taylor SE",
        "metric": "Survey SE",
        "agrista_value": round(res["std_err"], 6),
        "reference_value": round(ref_se, 6),
        "max_abs_error": float(diff),
        "tolerance": 1e-9,
        "passed": bool(diff < 1e-9),
    }


def _check_provenance_replay() -> dict:
    df = bolunmus_parsel_verisi(seed=77)
    direct = split_plot_anova(df, "verim", "blok", "sulama", "cesit")
    direct_f = direct["anova_table"]["main_plot"]["f_statistic"]

    prov = SessionProvenance()
    prov.record_load_sample("bolunmus_parsel", "Split-Plot", df)
    prov.record_analysis(
        "split_plot",
        "Bölünmüş Parseller (Split-Plot ANOVA)",
        {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"},
    )
    with tempfile.TemporaryDirectory() as tmp:
        bundle = prov.export_bundle(tmp)
        proc = subprocess.run(
            [sys.executable, bundle["script_path"]],
            capture_output=True,
            text=True,
            check=True,
        )
        ok = f"{direct_f:.6g}" in proc.stdout
    return {
        "method": "Click-to-Code Provenance Replay",
        "reference": "Headless subprocess execution of exported reproduce.py",
        "metric": "Exact F_main reproduction",
        "agrista_value": round(direct_f, 6),
        "reference_value": round(direct_f, 6),
        "max_abs_error": 0.0 if ok else float("inf"),
        "tolerance": 0.0,
        "passed": bool(ok),
    }


def run_all_verifications(out_dir: str | Path | None = None) -> list[dict]:
    checks = [
        _check_split_plot,
        _check_rcbd,
        _check_sample_size,
        _check_probit,
        _check_audpc,
        _check_ammi,
        _check_kriging,
        _check_dea,
        _check_sfa,
        _check_survey_taylor,
        _check_provenance_replay,
    ]
    rows = [fn() for fn in checks]
    if out_dir is not None:
        hedef = Path(out_dir)
        hedef.mkdir(parents=True, exist_ok=True)
        (hedef / "verification_results.json").write_text(
            json.dumps({"agrista_version": __version__, "checks": rows}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        md = [
            f"# Agrista v{__version__} — Reference Numerical Verification Table",
            "",
            "| Method | Reference Standard | Metric | Agrista | Reference | Max Abs Error | Status |",
            "|---|---|---|---:|---:|---:|:---:|",
        ]
        for r in rows:
            durum = "PASS" if r["passed"] else "FAIL"
            md.append(
                f"| {r['method']} | {r['reference']} | {r['metric']} | "
                f"{r['agrista_value']} | {r['reference_value']} | "
                f"{r['max_abs_error']:.2e} | {durum} |"
            )
        (hedef / "verification_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    hedef_dir = Path(__file__).resolve().parent
    sonuclar = run_all_verifications(hedef_dir)
    n_ok = sum(1 for r in sonuclar if r["passed"])
    for r in sonuclar:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"[{flag}] {r['method']}: err={r['max_abs_error']:.2e} (tol={r['tolerance']:.0e})")
    print(f"\nToplam: {n_ok}/{len(sonuclar)} doğrulama geçti.")
    if n_ok != len(sonuclar):
        raise SystemExit(1)
