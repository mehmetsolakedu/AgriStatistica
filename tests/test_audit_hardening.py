"""v1.1.1 denetim sertleştirme (audit hardening) ve 107-adaptör kapsam testleri.

Headless CI uyumluluğu için PySide6/qtbot kullanmaz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agrista import __version__
from agrista.analysis import (
    anova_one_way,
    linear_regression,
    one_sample_t_test,
    paired_t_test,
    roc_curve,
    t_test,
    twostep_cluster,
)
from agrista.experimental import FieldTrialAnalyzer
from agrista.gui.i18n import EN_STRINGS, t
from agrista.gui.registry import REGISTRY, format_result, get_spec, run_spec
from agrista.gui.updater import check_update, fetch_latest
from agrista.survival import cox_regression
from agrista.transform import compute, replace_missing
from agrista.viz.interactive import build_dashboard


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# P0: Kırık adaptörler, ROC bağ düzeltmesi ve Dashboard target koruması
# ---------------------------------------------------------------------------


class TestP0Fixes:
    def test_zaman_serisi_deg_all_four_choices(self):
        df = pd.DataFrame({"y": [10.0, 12.0, 15.0, 14.0, 18.0, 21.0, 20.0, 25.0]})
        spec = get_spec("zaman_serisi_deg")
        assert spec.params[1].choices == (
            "lag", "difference", "seasonal_difference", "moving_average",
        )
        for func_name in spec.params[1].choices:
            res = run_spec(
                spec.key, df.copy(),
                {"kolon": "y", "islev": func_name, "donem": 2, "pencere": 3, "yeni_sutun": f"y_{func_name}"},
            )
            assert isinstance(res, dict) and isinstance(res["dataframe"], pd.DataFrame)
            assert f"y_{func_name}" in res["dataframe"].columns

    def test_runs_test_median_and_mean_adapters(self):
        df = pd.DataFrame({"x": [1.0, 5.0, 2.0, 6.0, 1.5, 5.5, 2.5, 6.5, 1.2, 5.8]})
        for cut in ("median", "mean"):
            res = run_spec("runs_test", df, {"kolon": "x", "kesim": cut})
            assert np.isfinite(res["p_value"])
            assert res["n_runs"] >= 2

    def test_bootstrap_all_statistics(self):
        df = pd.DataFrame({"x": [10.0, 12.0, 11.0, 14.0, 13.0, 15.0, 12.5, 13.5]})
        for stat_name in ("mean", "median", "std"):
            res = run_spec(
                "bootstrap", df,
                {"kolon": "x", "istatistik": stat_name, "tekrar": 200, "guven": 0.95},
            )
            assert np.isfinite(res["point_estimate"])
            assert res["ci_lower"] <= res["ci_upper"]

    def test_roc_curve_tied_scores_exact_and_order_invariant(self):
        # 2 pozitif (skor=0.8, 0.5) ve 3 negatif (skor=0.5, 0.5, 0.2)
        # Tam Mann-Whitney U / AUC = (3 + 0.5*2 + 1) / 6 = 5/6
        y_true = [1, 1, 0, 0, 0]
        scores = [0.8, 0.5, 0.5, 0.5, 0.2]
        res1 = roc_curve(y_true, scores)
        assert res1["auc"] == pytest.approx(5.0 / 6.0, abs=1e-12)

        # Aynı bağlı puanlarda satır sırası ters çevrildiğinde AUC değişmemeli
        res2 = roc_curve(list(reversed(y_true)), list(reversed(scores)))
        assert res2["auc"] == pytest.approx(5.0 / 6.0, abs=1e-12)
        assert res1["fpr"] == pytest.approx(res2["fpr"], abs=1e-12)
        assert res1["tpr"] == pytest.approx(res2["tpr"], abs=1e-12)

    def test_build_dashboard_with_target_preserves_all_charts(self, tmp_path):
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            "verim": rng.normal(500, 40, 24),
            "nem": rng.normal(25, 4, 24),
            "azot": rng.normal(120, 15, 24),
            "cesit": ["A", "B", "C"] * 8,
        })
        out = tmp_path / "dash.html"
        res = build_dashboard(df, str(out), target="verim", title="Test Panel")
        html = out.read_text(encoding="utf-8")
        assert res["n_figures"] >= 5
        assert '"type":"histogram"' in html
        assert '"type":"heatmap"' in html
        assert '"type":"table"' in html
        assert '"type":"box"' in html


# ---------------------------------------------------------------------------
# P1: Güvenlik, Pandas 3 StringDtype, tam EN çevirisi, LICENSE & CITATION.cff
# ---------------------------------------------------------------------------


class TestP1Fixes:
    @pytest.mark.parametrize("bad_expr", [
        "",
        "   ",
        "@pd.Series([1,2,3])",
        "a.__class__.__mro__",
        "__import__('os').system('echo x')",
    ])
    def test_compute_blocks_unsafe_expressions(self, bad_expr):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        with pytest.raises(ValueError):
            compute(df, "c", bad_expr)

    def test_compute_allows_safe_arithmetic(self):
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]})
        out = compute(df, "c", "a * 2 + b")
        assert out["c"].tolist() == [6.0, 9.0, 12.0]

    def test_replace_missing_pandas3_string_dtype_raises_value_error(self):
        df = pd.DataFrame({"cesit": pd.Series(["A", None, "B"], dtype="str")})
        with pytest.raises(ValueError, match="yalnızca sayısal"):
            replace_missing(df, ["cesit"], method="mean")

    def test_i18n_complete_coverage_for_all_107_specs_and_params(self):
        missing_labels = [
            spec.label for spec in REGISTRY
            if spec.label not in EN_STRINGS or t(spec.label, "en") == spec.label
        ]
        assert missing_labels == [], f"Çevrilmemiş analiz başlıkları: {missing_labels}"

        # Simgesel/uluslararası adlar hariç tüm parametre etiketleri EN_STRINGS içinde olmalı
        missing_params = sorted({
            p.label for spec in REGISTRY for p in spec.params
            if p.label not in EN_STRINGS
        })
        assert missing_params == [], f"Çevrilmemiş Param.label'lar: {missing_params}"

    def test_license_and_citation_cff_present_and_synced(self):
        lic = ROOT / "LICENSE"
        cff = ROOT / "CITATION.cff"
        assert lic.exists()
        assert "MIT License" in lic.read_text(encoding="utf-8")
        assert cff.exists()
        cff_text = cff.read_text(encoding="utf-8")
        assert f'version: "{__version__}"' in cff_text
        assert "license: MIT" in cff_text


# ---------------------------------------------------------------------------
# P2/P3: Inf koruması, Duncan delegasyonu, Cox yakınsama, RNG, URL şeması
# ---------------------------------------------------------------------------


class TestP2P3Fixes:
    def test_parametric_tests_ignore_inf_cleanly(self):
        x = [10.0, 12.0, 11.0, 13.0, 14.0, np.inf, -np.inf]
        y = [15.0, 17.5, 15.5, 18.2, 19.3, 20.0, np.inf]

        r_one = one_sample_t_test(x, 10.0)
        assert np.isfinite(r_one["t_statistic"]) and r_one["n"] == 5

        r_two = t_test(x, y)
        assert np.isfinite(r_two["t_statistic"]) and r_two["group1_mean"] == pytest.approx(12.0)

        r_pair = paired_t_test(x[:6], y[:6])
        assert np.isfinite(r_pair["t_statistic"]) and r_pair["n_pairs"] == 5

        r_anova = anova_one_way(x, y, [21.0, 22.0, 23.0, 24.0, 25.0])
        assert np.isfinite(r_anova["f_statistic"]) and r_anova["p_value"] < 0.01

        r_reg = linear_regression(x[:6], y[:6])
        assert np.isfinite(r_reg["coefficients"]["slope"]) and r_reg["n_obs"] == 5

        r_roc = roc_curve([1, 1, 0, 0, 1], [0.9, 0.7, 0.3, 0.1, np.inf])
        assert np.isfinite(r_roc["auc"]) and r_roc["n_positive"] == 2 and r_roc["n_negative"] == 2

    def test_field_trial_duncan_delegates_to_real_studentized_range(self):
        df = pd.DataFrame({
            "uygulama": ["T1"] * 4 + ["T2"] * 4 + ["T3"] * 4,
            "verim": [10.0, 10.5, 9.8, 10.2, 15.0, 15.4, 14.8, 15.2, 22.0, 22.5, 21.8, 22.3],
        })
        res = FieldTrialAnalyzer(df).Duncan_test("verim", "uygulama")
        assert res["sorted_treatments"][0][0] == "T3"
        assert "group_labels" in res
        assert "critical_ranges" in res
        assert "significant_matrix" in res
        assert res["group_labels"]["T3"] != res["group_labels"]["T1"]
        assert res["anova_p_value"] < 0.001

    def test_cox_regression_step_halving_and_converged_flag(self):
        rng = np.random.default_rng(42)
        n = 60
        x = rng.normal(0, 1, n)
        hazard = np.exp(0.7 * x)
        time = rng.exponential(1.0 / hazard)
        event = (time < np.quantile(time, 0.8)).astype(int)
        res = cox_regression(time, event, x)
        assert res["converged"] is True
        assert np.isfinite(res["coefficients"][0])
        assert res["coefficients"][0] > 0.2

    def test_twostep_cluster_does_not_mutate_global_rng(self):
        rng = np.random.default_rng(12)
        df = pd.DataFrame({
            "x1": np.r_[rng.normal(0, 0.3, 15), rng.normal(5, 0.3, 15)],
            "x2": np.r_[rng.normal(0, 0.3, 15), rng.normal(5, 0.3, 15)],
        })
        np.random.seed(12345)
        state_before = np.random.get_state()[1].copy()
        r1 = twostep_cluster(df, ["x1", "x2"], max_clusters=4, seed=42)
        state_after = np.random.get_state()[1].copy()
        r2 = twostep_cluster(df, ["x1", "x2"], max_clusters=4, seed=42)

        assert np.array_equal(state_before, state_after)
        assert r1["n_clusters"] == r2["n_clusters"] == 2
        assert r1["bic"] == r2["bic"]

    @pytest.mark.parametrize("bad_url", [
        "file:///etc/passwd",
        "ftp://example.com/latest.json",
        "javascript:alert(1)",
        "/local/path.json",
    ])
    def test_updater_rejects_non_http_schemes(self, bad_url):
        with pytest.raises(ValueError, match="Desteklenmeyen URL şeması"):
            fetch_latest(bad_url)
        assert check_update("1.1.0", url=bad_url) is None


# ---------------------------------------------------------------------------
# Tüm 107 GUI REGISTRY adaptörünün uçtan uca canlı yürütme denetimi
# ---------------------------------------------------------------------------


def _build_adapter_fixtures() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(2026)
    n = 48

    # Genel çok-amaçlı tablo
    grp3 = ["G1", "G2", "G3"] * (n // 3)
    grp2 = ["A", "B"] * (n // 2)
    x1 = rng.normal(10, 2, n)
    x2 = 0.6 * x1 + rng.normal(5, 1.5, n)
    x3 = rng.normal(20, 3, n)
    x4 = rng.normal(30, 4, n)
    y = 2.0 * x1 - 0.5 * x2 + np.where(np.array(grp2) == "A", 3.0, 0.0) + rng.normal(0, 1.0, n)
    bin_y = (y > np.median(y)).astype(int)
    ord_y = pd.qcut(y, 3, labels=[1, 2, 3]).astype(int)
    kume = np.repeat(np.arange(1, 9), n // 8)
    ts = 50 + np.arange(n) * 0.8 + 5 * np.sin(2 * np.pi * np.arange(n) / 4) + rng.normal(0, 1.0, n)
    general = pd.DataFrame({
        "y": y,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "x4": x4,
        "once": x1,
        "sonra": x1 + rng.normal(1.2, 0.5, n),
        "grup2": grp2,
        "grup3": grp3,
        "faktor2": (["F1"] * 12 + ["F2"] * 12) * 2,
        "bin_y": bin_y,
        "ord_y": ord_y,
        "skor": np.clip((y - y.min()) / (y.max() - y.min()), 0.01, 0.99),
        "agirlik": rng.uniform(0.8, 1.5, n),
        "kume": kume,
        "tabaka": np.repeat(["S1", "S2"], n // 2),
        "psu": np.repeat([f"P{i}" for i in range(1, 13)], n // 12),
        "mr1": rng.integers(0, 2, n),
        "mr2": rng.integers(0, 2, n),
        "mr3": rng.integers(0, 2, n),
        "zaman": rng.exponential(10.0, n) + 0.5,
        "olay": rng.choice([0, 1], size=n, p=[0.25, 0.75]),
        "ts": ts,
        "musteri": [f"M{i % 12}" for i in range(n)],
        "tarih": pd.date_range("2025-01-01", periods=n, freq="7D").strftime("%Y-%m-%d"),
        "tutar": rng.uniform(50, 500, n),
        "pos_x": rng.uniform(10, 50, n),
        "pos_y": rng.uniform(20, 100, n),
        "denek": np.arange(1, n + 1),
        "eksik_x": np.where(np.arange(n) % 10 == 0, np.nan, x1),
    })

    # RCBD
    rcbd = pd.DataFrame([
        {"blok": f"B{b}", "uygulama": f"T{t}", "verim": 100 + 8 * t + 2 * b + rng.normal(0, 1.5)}
        for b in range(1, 5) for t in range(1, 5)
    ])

    # Latin square 4x4
    letters = [
        ["A", "B", "C", "D"],
        ["B", "C", "D", "A"],
        ["C", "D", "A", "B"],
        ["D", "A", "B", "C"],
    ]
    eff = {"A": 10, "B": 14, "C": 18, "D": 22}
    latin = pd.DataFrame([
        {"satir": f"R{r}", "sutun": f"C{c}", "uygulama": letters[r][c],
         "verim": eff[letters[r][c]] + rng.normal(0, 0.8)}
        for r in range(4) for c in range(4)
    ])

    # Split-plot
    split = pd.DataFrame([
        {"blok": f"B{b}", "sulama": sul, "cesit": ces,
         "verim": 400 + (50 if sul == "Yogun" else 0) + (30 if ces == "C3" else 0) + rng.normal(0, 5)}
        for b in range(1, 5) for sul in ("Kuru", "Normal", "Yogun") for ces in ("C1", "C2", "C3")
    ])

    # GxE (AMMI, GGE, stabilite)
    gxe = pd.DataFrame([
        {"genotip": f"G{g}", "cevre": f"E{e}",
         "verim": 300 + 20 * g + 15 * e + 5 * (g % 2) * e + rng.normal(0, 3)}
        for g in range(1, 6) for e in range(1, 5) for _ in range(2)
    ])

    # Hastalık (AUDPC, epidemic fit)
    disease = pd.DataFrame({
        "gun": [0.0, 7.0, 14.0, 21.0, 28.0, 35.0, 42.0],
        "siddet": [0.03, 0.08, 0.18, 0.38, 0.62, 0.81, 0.91],
    })

    # Doz-yanıt (Probit LC50, Log-logistic GR50)
    dose = pd.DataFrame({
        "doz": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
        "olen": [2, 5, 12, 20, 27, 29],
        "toplam": [30, 30, 30, 30, 30, 30],
        "yanit": [95.0, 82.0, 60.0, 32.0, 14.0, 5.0],
    })

    # Duyusal panel (Hedonik, Panel ANOVA, Kendall W)
    sensory = pd.DataFrame([
        {"ornek": f"O{o}", "panelist": f"P{p}",
         "puan": float(np.clip(5 + o + rng.normal(0, 0.6), 1, 9))}
        for o in range(1, 5) for p in range(1, 9)
    ])

    # Laktasyon
    days = np.array([15, 45, 75, 105, 135, 165, 195, 225, 255, 285], dtype=float)
    milk = 18.0 * (days ** 0.22) * np.exp(-0.0035 * days) + rng.normal(0, 0.3, len(days))
    lactation = pd.DataFrame({"gun": days, "sut": milk})

    # RSM + Taguchi
    f1 = np.tile([-1.0, 0.0, 1.0], 9)
    f2 = np.repeat([-1.0, 0.0, 1.0], 9)
    rsm_df = pd.DataFrame({
        "f1": f1, "f2": f2,
        "verim": 50 - 3 * f1**2 - 2 * f2**2 + 1.5 * f1 + rng.normal(0, 0.5, len(f1)),
    })

    # Spatial (Variogram, Kriging)
    spatial = pd.DataFrame({
        "x": rng.uniform(0, 100, 30),
        "y": rng.uniform(0, 100, 30),
    })
    spatial["deger"] = 20 + 0.08 * spatial["x"] - 0.05 * spatial["y"] + rng.normal(0, 1.0, 30)

    # DEA + SFA
    econ = pd.DataFrame({
        "girdi1": rng.uniform(10, 50, 25),
        "girdi2": rng.uniform(5, 30, 25),
    })
    econ["cikti"] = (
        2.5 * (econ["girdi1"] ** 0.5) * (econ["girdi2"] ** 0.4)
        * np.exp(rng.normal(0, 0.08, 25) - np.abs(rng.normal(0, 0.15, 25)))
    )

    return {
        "general": general,
        "rcbd": rcbd,
        "latin": latin,
        "split": split,
        "gxe": gxe,
        "disease": disease,
        "dose": dose,
        "sensory": sensory,
        "lactation": lactation,
        "rsm": rsm_df,
        "spatial": spatial,
        "econ": econ,
    }


def test_all_107_registry_adapters_execute_cleanly():
    fx = _build_adapter_fixtures()
    g = fx["general"]

    cases: dict[str, tuple[pd.DataFrame, dict]] = {
        "veri_bilgisi": (g, {}),
        "sirala": (g, {"kolonlar": ["y"], "yon": "artan"}),
        "eksik_sil": (g, {"kolonlar": ["eksik_x"]}),
        "yinelenen": (g, {"kolonlar": ["grup3"]}),
        "toplu_ozet": (g, {"kirilim": ["grup3"], "deger": "y", "islev": "mean"}),
        "vaka_agirlik": (g, {"agirlik": "agirlik"}),
        "dosya_bol": (g, {"grup": "grup3"}),
        "compute": (g, {"yeni_sutun": "oran_x", "ifade": "x1 + x2"}),
        "recode": (g, {"kolon": "grup2", "esleme": "A=1, B=0", "yeni_sutun": "g2_num"}),
        "oto_recode": (g, {"kolon": "grup3", "yeni_sutun": "g3_kod"}),
        "binning": (g, {"kolon": "y", "kutu": 4, "yontem": "equal_width", "yeni_sutun": "y_bin"}),
        "rank_cases": (g, {"kolon": "y", "yon": "artan", "yeni_sutun": "y_sira"}),
        "impute": (g, {"kolonlar": ["eksik_x"], "yontem": "mean"}),
        "zaman_serisi_deg": (g, {"kolon": "ts", "islev": "lag", "donem": 1, "pencere": 3, "yeni_sutun": "ts_lag"}),
        "betimsel": (g, {"kolonlar": ["y", "x1"]}),
        "frekans": (g, {"kolonlar": ["grup3"]}),
        "capraz": (g, {"satir": "grup2", "sutun": "grup3"}),
        "oran": (g, {"pay": "pos_y", "payda": "pos_x", "grup": ""}),
        "normallik": (g, {"kolon": "y"}),
        "homojenlik": (g, {"yanit": "y", "grup": "grup3"}),
        "tek_orneklem_t": (g, {"kolon": "y", "deger": 15.0}),
        "bagimsiz_t": (g, {"yanit": "y", "grup": "grup2"}),
        "eslestirilmis_t": (g, {"once": "once", "sonra": "sonra"}),
        "anova_tukey": (g, {"yanit": "y", "grup": "grup3"}),
        "duncan": (g, {"yanit": "y", "grup": "grup3"}),
        "means_rapor": (g, {"yanit": "y", "gruplar": ["grup2", "grup3"]}),
        "glm_univariate": (g, {"yanit": "y", "faktorler": ["grup2"], "kovaryetler": ["x1"], "ss_tipi": "3"}),
        "glm_tekrarli": (g, {"kosullar": ["once", "sonra", "x3"], "denek": "denek"}),
        "mann_whitney": (g, {"yanit": "y", "grup": "grup2"}),
        "kruskal_wallis": (g, {"yanit": "y", "grup": "grup3"}),
        "wilcoxon": (g, {"once": "once", "sonra": "sonra"}),
        "friedman": (g, {"kolonlar": ["once", "sonra", "x3"]}),
        "ks_one": (g, {"kolon": "y"}),
        "runs_test": (g, {"kolon": "y", "kesim": "median"}),
        "binomial_test": (g, {"kolon": "bin_y", "oran": 0.5}),
        "korelasyon": (g, {"kolonlar": ["y", "x1", "x2"], "yontem": "pearson"}),
        "kismi_kor": (g, {"x": "y", "y": "x2", "kontrol": ["x1"], "yontem": "pearson"}),
        "mesafe": (g, {"kolonlar": ["x1", "x2", "x3"], "olcu": "euclidean", "aralik": "variables"}),
        "cronbach": (g, {"kolonlar": ["x1", "x2", "once", "sonra"]}),
        "basit_reg": (g, {"x": "x1", "y": "y"}),
        "coklu_reg": (g, {"yanit": "y", "degiskenler": ["x1", "x2"]}),
        "wls_reg": (g, {"x": "x1", "y": "y"}),
        "multinom": (g, {"yanit": "grup3", "degiskenler": ["x1", "x2"]}),
        "ordlogit": (g, {"yanit": "ord_y", "degiskenler": ["x1", "x2"]}),
        "gee": (g, {"yanit": "y", "degiskenler": ["x1", "x2"], "grup": "kume", "aile": "gaussian", "yapi": "exchangeable"}),
        "glmm": (g, {"yanit": "y", "sabitler": ["x1", "x2"], "grup": "kume", "aile": "gaussian"}),
        "faktor": (g, {"kolonlar": ["x1", "x2", "x3", "x4"], "n_faktor": 2, "dondurme": "varimax"}),
        "pca": (g, {"kolonlar": ["x1", "x2", "x3", "x4"], "bilesen": 2}),
        "uyusum": (g, {"satir": "grup3", "sutun": "faktor2", "boyut": 1}),
        "mds": (g, {"kolonlar": ["x1", "x2", "x3"], "boyut": 2}),
        "discriminant": (g, {"grup": "grup3", "degiskenler": ["x1", "x2", "x3"]}),
        "knn": (g, {"grup": "grup3", "degiskenler": ["x1", "x2", "x3"], "k": 5}),
        "twostep": (g, {"kolonlar": ["x1", "x2"], "maks_kume": 4}),
        "kmeans": (g, {"kolonlar": ["x1", "x2"], "k": 3}),
        "ses": (g, {"kolon": "ts", "alpha": 0.3}),
        "holt_winters": (g, {"kolon": "ts", "periyot": 4, "ufuk": 4}),
        "ayristirma": (g, {"kolon": "ts", "periyot": 4, "model": "additive"}),
        "arima": (g, {"kolon": "ts", "p": 1, "d": 1, "q": 0, "ufuk": 3}),
        "kaplan_meier": (g, {"zaman": "zaman", "olay": "olay"}),
        "log_rank": (g, {"zaman": "zaman", "olay": "olay", "grup": "grup2"}),
        "life_tables": (g, {"zaman": "zaman", "olay": "olay", "aralik": 2.0}),
        "cox": (g, {"zaman": "zaman", "olay": "olay", "degiskenler": ["x1", "x2"]}),
        "xbar_r": (g, {"kolon": "y", "altgrup": 4}),
        "pareto": (g, {"kolon": "grup3"}),
        "cpk": (g, {"kolon": "y", "lsl": 5.0, "usl": 35.0}),
        "roc": (g, {"gercek": "bin_y", "skor": "skor"}),
        "bootstrap": (g, {"kolon": "y", "istatistik": "mean", "tekrar": 100, "guven": 0.95}),
        "loglinear": (g, {"satir": "grup2", "sutun": "grup3"}),
        "custom_tables": (g, {"satirlar": ["grup2"], "sutunlar": ["grup3"], "deger": "y"}),
        "multresp": (g, {"kolonlar": ["mr1", "mr2", "mr3"], "deger": 1}),
        "case_summaries": (g, {"kolonlar": ["y", "x1"], "n": 10}),
        "rfm": (g, {"musteri": "musteri", "tarih": "tarih", "tutar": "tutar"}),
        "prospect": (g, {"yanit": "bin_y", "degiskenler": ["x1", "x2"]}),
        "svy_mean": (g, {"degisken": "y", "agirlik": "agirlik", "psu": "psu", "tabaka": "tabaka"}),
        "svy_ratio": (g, {"pay": "pos_y", "payda": "pos_x", "agirlik": "agirlik", "psu": "psu", "tabaka": "tabaka"}),
        "svy_logit": (g, {"yanit": "bin_y", "degiskenler": ["x1", "x2"], "agirlik": "agirlik", "psu": "psu", "tabaka": "tabaka"}),
        "rcbd_anova": (fx["rcbd"], {"yanit": "verim", "uygulama": "uygulama", "blok": "blok"}),
        "latin_square": (fx["latin"], {"yanit": "verim", "satir": "satir", "sutun": "sutun", "uygulama": "uygulama"}),
        "factorial": (fx["split"], {"yanit": "verim", "faktorler": ["sulama", "cesit"]}),
        "split_plot": (fx["split"], {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"}),
        "split_plot_gen": (g, {"ana": "Kuru,Normal,Yogun", "alt": "C1,C2,C3", "blok": 3}),
        "sample_size": (g, {"fark": 1.0, "std": 2.0, "alpha": 0.05, "guc": 0.8}),
        "audpc": (fx["disease"], {"zaman": "gun", "siddet": "siddet"}),
        "disease_fit": (fx["disease"], {"zaman": "gun", "siddet": "siddet", "model": "logistic"}),
        "probit_lc50": (fx["dose"], {"doz": "doz", "olen": "olen", "toplam": "toplam", "log_doz": True}),
        "loglogistic_gr50": (fx["dose"], {"doz": "doz", "yanit": "yanit"}),
        "abbott": (g, {"kontrol": 90.0, "uygulama": 18.0}),
        "path_analysis": (g, {"hedef": "y", "degiskenler": ["x1", "x2", "x3"]}),
        "ammi": (fx["gxe"], {"genotip": "genotip", "cevre": "cevre", "yanit": "verim", "n_ipca": 2}),
        "gge": (fx["gxe"], {"genotip": "genotip", "cevre": "cevre", "yanit": "verim"}),
        "stabilite": (fx["gxe"], {"genotip": "genotip", "cevre": "cevre", "yanit": "verim"}),
        "cluster_gen": (g, {"kolonlar": ["x1", "x2", "x3"], "kume": 3, "yontem": "ward"}),
        "mahalanobis": (g, {"kolonlar": ["x1", "x2"], "grup": "grup3"}),
        "hedonik": (fx["sensory"], {"ornek": "ornek", "panelist": "panelist", "puan": "puan"}),
        "panel_anova": (fx["sensory"], {"puan": "puan", "ornek": "ornek", "panelist": "panelist"}),
        "kendall_w": (g, {"kolonlar": ["x1", "x2", "x3"]}),
        "animal_lmm": (g, {"yanit": "y", "sabitler": ["x1", "x2"], "grup": "kume"}),
        "wood_laktasyon": (fx["lactation"], {"zaman": "gun", "sut": "sut"}),
        "laktasyon_ozet": (fx["lactation"], {"sut": "sut", "aralik": 30.0}),
        "rsm_opt": (fx["rsm"], {"yanit": "verim", "faktorler": ["f1", "f2"], "hedef": "maksimum"}),
        "taguchi": (fx["rsm"], {"yanit": "verim", "faktorler": ["f1", "f2"], "hedef": "larger"}),
        "varyogram": (fx["spatial"], {"x": "x", "y": "y", "deger": "deger", "lag": 8, "model": "spherical"}),
        "kriging": (fx["spatial"], {"x": "x", "y": "y", "deger": "deger", "model": "spherical", "izgara": 8}),
        "dea": (fx["econ"], {"girdiler": ["girdi1", "girdi2"], "ciktilar": ["cikti"], "model": "CCR"}),
        "sfa": (fx["econ"], {"cikti": "cikti", "girdiler": ["girdi1", "girdi2"], "log_donusum": True}),
        "benimseme_logit": (g, {"yanit": "bin_y", "degiskenler": ["x1", "x2"], "baglanti": "logit"}),
        "kismi_butce": (g, {"ek_gelir": 10000.0, "azalan_maliyet": 2500.0, "ek_maliyet": 6000.0, "azalan_gelir": 0.0}),
    }

    registry_keys = {spec.key for spec in REGISTRY}
    assert set(cases.keys()) == registry_keys, (
        f"Eksik={registry_keys - set(cases.keys())}, Fazla={set(cases.keys()) - registry_keys}"
    )

    for spec in REGISTRY:
        df, params = cases[spec.key]
        res = run_spec(spec.key, df.copy(), params)
        assert res is not None, f"{spec.key} None döndü"
        if not spec.mutates_df:
            txt = format_result(res)
            assert isinstance(txt, str) and len(txt.strip()) > 0


def test_paper_case_studies_reproduce_end_to_end(tmp_path):
    from benchmarks.paper_case_studies import run_all_case_studies

    summary = run_all_case_studies(tmp_path)
    assert (tmp_path / "case_studies_summary.json").exists()
    c1 = summary["case_study_1_yates_split_plot"]
    c2 = summary["case_study_2_beall_guardrail"]
    c3 = summary["case_study_3_immer_barley_met"]
    assert c1["assumption_guardrail"]["status"] == "OK"
    assert c1["provenance"]["headless_replay_verified"] is True
    assert c2["raw"]["assumption_guardrail"]["status"] == "WARNING"
    assert c2["log_transformed"]["assumption_guardrail"]["status"] == "OK"
    assert c3["ammi_5x12"]["ipca1_plus_2_pct"] > 70.0
