"""Agrista GUI grafik paneli testleri (16 tip + etkileşimli denetimler)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def df():
    rng = np.random.default_rng(15)
    n = 30
    return pd.DataFrame({
        "grup": ["A"] * 15 + ["B"] * 15,
        "x": rng.normal(10, 2, n),
        "y": rng.normal(12, 2.5, n),
        "gercek": [0] * 15 + [1] * 15,
        "skor": np.concatenate([rng.uniform(0.1, 0.5, 15), rng.uniform(0.5, 0.95, 15)]),
        "zaman": rng.exponential(8, n),
        "olay": rng.integers(0, 2, n),
    })


@pytest.fixture
def panel(qtbot, df):
    from agrista.gui.chart_view import ChartPanel
    from agrista.viz import AgristaPlotter
    p = ChartPanel(df)
    qtbot.addWidget(p)
    yield p
    AgristaPlotter.close()


class TestChartPanel:
    def test_16_tip_kayitli(self):
        from agrista.gui.chart_view import CHART_TYPES
        assert len(CHART_TYPES) == 16

    def test_etkilesimli_kontroller_mevcut(self, panel):
        assert panel.tip_secici.count() == 16
        assert panel.tema_secici.count() == 4
        assert "degisken" in panel._alan_kutulari
        assert panel.uret_btn.isEnabled()
        assert not panel.kaydet_btn.isEnabled()

    def test_tip_degisince_alanlar_guncellenir(self, panel):
        panel.tip_secici.setCurrentText("Saçılım")
        assert set(panel._alan_kutulari.keys()) == {"x", "y"}
        panel.tip_secici.setCurrentText("Korelasyon Isı Haritası")
        assert panel._alan_kutulari == {}

    def test_ui_butonla_grafik_uret(self, panel):
        panel.tip_secici.setCurrentText("Histogram")
        panel._alan_kutulari["degisken"].setCurrentText("x")
        panel.tema_secici.setCurrentText("yayin")
        panel.uret_btn.click()
        assert panel._son_figur is not None
        assert panel.kaydet_btn.isEnabled()
        assert panel.plotter.theme == "yayin"

    def test_histogram_uret(self, panel):
        fig = panel.uret("Histogram", {"degisken": "x"})
        assert len(fig.axes) >= 1

    def test_scatter_uret(self, panel):
        fig = panel.uret("Saçılım", {"x": "x", "y": "y"})
        assert len(fig.axes) >= 1

    def test_violin_uret(self, panel):
        fig = panel.uret("Violin", {"grup": "grup", "yanit": "y"})
        assert len(fig.axes) >= 1

    def test_yeni_grafik_tipleri(self, panel):
        assert len(panel.uret("Hexbin Yoğunluk", {"x": "x", "y": "y"}).axes) >= 1
        assert len(panel.uret("Bland-Altman", {"x": "x", "y": "y"}).axes) >= 1
        assert len(panel.uret("ROC Eğrisi", {"gercek": "gercek", "skor": "skor"}).axes) >= 1
        assert len(panel.uret("Sağkalım (KM)", {"zaman": "zaman", "olay": "olay"}).axes) >= 1

    def test_isi_haritasi_alansiz(self, panel):
        fig = panel.uret("Korelasyon Isı Haritası", {})
        assert len(fig.axes) >= 1

    def test_bilinmeyen_tip_hatasi(self, panel):
        with pytest.raises(ValueError):
            panel.uret("Olmayan", {})

    def test_kaydet_png_ve_html(self, panel, tmp_path):
        panel.uret("Histogram", {"degisken": "x"})
        png = tmp_path / "g.png"
        html_out = tmp_path / "g.html"
        panel.kaydet(str(png))
        panel.kaydet(str(html_out))
        assert png.exists() and png.stat().st_size > 0
        assert html_out.exists() and html_out.stat().st_size > 0

    def test_eksik_deger_hatasi(self, panel):
        with pytest.raises(ValueError):
            panel.uret("Saçılım", {"x": "x"})
