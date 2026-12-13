"""v1.1 testleri: Click-to-Code Provenance, Otomatik Varsayım Bekçisi, TR/EN Dil ve Referans Benchmark."""

import json
import os
import subprocess
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

from agrista.analysis import check_parametric_assumptions
from agrista.gui.provenance import SessionProvenance
from agrista.gui.sample_datasets import bolunmus_parsel_verisi, ciftlik_verim_verisi


class TestAssumptionGuardrail:
    def test_normal_homoscedastic_groups_pass(self):
        rng = np.random.default_rng(10)
        df = pd.DataFrame({
            "grup": ["A"] * 40 + ["B"] * 40,
            "y": np.concatenate([rng.normal(10, 1.0, 40), rng.normal(12, 1.0, 40)]),
        })
        res = check_parametric_assumptions("bagimsiz_t", df, {"yanit": "y", "grup": "grup"}, lang="en")
        assert res is not None
        assert res["status"] == "OK"
        assert res["all_passed"] is True
        assert res["normality"]["passed"] is True
        assert res["homogeneity"]["passed"] is True
        assert "satisfied" in res["recommendation"].lower()

    def test_skewed_and_unequal_variance_warns_and_recommends(self):
        rng = np.random.default_rng(11)
        df = pd.DataFrame({
            "grup": ["A"] * 50 + ["B"] * 50 + ["C"] * 50,
            "y": np.concatenate([
                rng.exponential(1.0, 50),
                rng.exponential(8.0, 50),
                rng.exponential(20.0, 50),
            ]),
        })
        res_tr = check_parametric_assumptions("anova_tukey", df, {"yanit": "y", "grup": "grup"}, lang="tr")
        assert res_tr["status"] == "WARNING"
        assert res_tr["all_passed"] is False
        assert "Kruskal-Wallis" in res_tr["recommendation"]

        res_en = check_parametric_assumptions("bagimsiz_t", df, {"yanit": "y", "grup": "grup"}, lang="en")
        assert res_en["status"] == "WARNING"
        assert "Mann-Whitney U" in res_en["recommendation"]

    def test_regression_heteroscedasticity_breusch_pagan(self):
        rng = np.random.default_rng(12)
        x = np.linspace(1, 50, 120)
        y = 2.0 + 1.5 * x + rng.normal(0, 0.5 * x, 120)
        df = pd.DataFrame({"x": x, "y": y})
        res = check_parametric_assumptions("basit_reg", df, {"x": "x", "y": "y"}, lang="tr")
        assert res["homogeneity"]["test"] == "Breusch-Pagan"
        assert res["homogeneity"]["passed"] is False
        assert res["status"] == "WARNING"
        assert "WLS" in res["recommendation"]

    def test_split_plot_and_nonparametric_return(self):
        df = bolunmus_parsel_verisi()
        sp = check_parametric_assumptions(
            "split_plot",
            df,
            {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"},
        )
        assert sp is not None and "normality" in sp
        assert check_parametric_assumptions("kruskal_wallis", df, {}) is None


class TestClickToCodeProvenance:
    def test_export_and_subprocess_replay_exact_match(self, tmp_path):
        df = ciftlik_verim_verisi(n=60, seed=42)
        csv_path = tmp_path / "farm.csv"
        df.to_csv(csv_path, index=False)

        prov = SessionProvenance()
        prov.record_load_file(str(csv_path), df)
        # Dönüşüm + geri al (script'e girmemeli)
        prov.record_analysis("compute", "Compute", {"yeni_sutun": "gecici", "ifade": "alan_ha * 2"}, mutates_df=True)
        prov.record_undo()
        # Kalıcı dönüşüm + analiz + grafik
        prov.record_analysis("compute", "Compute", {"yeni_sutun": "toplam_uretim", "ifade": "verim_ton_ha * alan_ha"}, mutates_df=True)
        prov.record_analysis("anova_tukey", "Tek yönlü ANOVA + Tukey HSD", {"yanit": "verim_ton_ha", "grup": "urun"})
        prov.record_chart("Histogram", {"degisken": "verim_ton_ha"}, "agrista")

        bundle_dir = tmp_path / "repro_bundle"
        info = prov.export_bundle(bundle_dir)
        assert info["active_steps"] == 3

        manifest = json.loads((bundle_dir / "provenance.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == "agrista.provenance.v1"
        assert manifest["data_source"]["sha256"]
        assert len(manifest["steps"]) == 4  # undone adım da denetim günlüğünde korunur
        assert manifest["steps"][0]["active"] is False

        script_text = (bundle_dir / "reproduce.py").read_text(encoding="utf-8")
        assert "PySide6" not in script_text or "no GUI" in script_text
        assert "gecici" not in script_text

        # Gerçek alt süreçte çalıştır (GUI'siz)
        proc = subprocess.run(
            [sys.executable, str(bundle_dir / "reproduce.py")],
            cwd=str(bundle_dir),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "f_statistic" in proc.stdout
        assert (bundle_dir / "repro_chart_01.png").exists()


class TestReferenceVerificationSuite:
    def test_all_11_reference_checks_pass(self, tmp_path):
        from benchmarks.verify_reference import run_all_verifications

        rows = run_all_verifications(tmp_path)
        assert len(rows) == 11
        assert all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]
        assert (tmp_path / "verification_results.json").exists()
        assert (tmp_path / "verification_table.md").exists()


class TestGuiV11Features:
    def test_language_toggle_provenance_and_guardrail_in_window(self, qtbot, tmp_path, monkeypatch):
        pytest.importorskip("PySide6")
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.main_window import MainWindow
        from agrista.gui.registry import get_spec

        w = MainWindow()
        qtbot.addWidget(w)
        w.load_sample_dataset("bolunmus_parsel")

        # İngilizce geçiş
        w.dil_uygula("en")
        basliklar = [a.text() for a in w.menuBar().actions()]
        assert basliklar[0] == "📁 File"
        assert basliklar[4] == "🌾 Agricultural Sciences"
        assert w.sekmeler.tabText(0) == "Results"
        assert w.sekmeler.tabText(1) == "Charts"
        assert len(w.df) == 36  # veri korunmalı

        # Parametrik analiz -> assumption_guardrail İngilizce görünmeli
        spec = get_spec("split_plot")
        monkeypatch.setattr(AnalysisDialog, "exec", lambda self: 1)
        monkeypatch.setattr(
            AnalysisDialog,
            "degerler",
            lambda self: {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"},
        )
        w.analiz_calistir(spec)
        metin = w.sonuc_paneli.toPlainText()
        assert "assumption_guardrail:" in metin
        assert "Shapiro-Wilk" in metin

        # Tekrarlanabilir paket dışa aktarımı
        out = w.export_reproducible_bundle(str(tmp_path / "out_bundle"))
        assert out["active_steps"] == 1
        assert (tmp_path / "out_bundle" / "reproduce.py").exists()

        # Türkçeye geri dönüş
        w.dil_uygula("tr")
        assert [a.text() for a in w.menuBar().actions()][0] == "📁 Dosya"
