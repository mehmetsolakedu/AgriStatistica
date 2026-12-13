"""Agrista GUI pencere widget testleri (pytest-qt, offscreen)."""
import pandas as pd
import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def pencere(qtbot):
    from agrista.gui.main_window import MainWindow
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _csv(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "a", "b"]})
    yol = tmp_path / "veri.csv"
    df.to_csv(yol, index=False)
    return str(yol)


def _tum_eylemler(menu):
    sonuc = []
    for a in menu.actions():
        if a.menu() is not None:
            sonuc.extend(_tum_eylemler(a.menu()))
        elif not a.isSeparator():
            sonuc.append(a)
    return sonuc


class TestMainWindow:
    def test_temiz_menu_cubugu_ve_sifir_planlaniyor(self, pencere):
        bar = pencere.menuBar()
        basliklar = [a.text() for a in bar.actions()]
        assert basliklar == [
            "📁 Dosya",
            "🗃️ Veri",
            "🔁 Dönüşüm",
            "📊 Analiz",
            "🌾 Tarım Branşları",
            "🎨 Grafikler",
            "👁 Görünüm",
            "❓ Yardım",
        ]
        # Hiçbir menüde devre dışı "(planlanıyor)" öğesi kalmamalı
        tum_metinler = []
        for a in bar.actions():
            tum_metinler.extend(e.text() for e in _tum_eylemler(a.menu()))
        assert not any("(planlanıyor)" in m for m in tum_metinler)
        assert len(tum_metinler) >= 90

    def test_veri_acma_ve_kaydetme(self, pencere, tmp_path):
        pencere.open_file(_csv(tmp_path))
        assert pencere.model.rowCount() == 4
        assert pencere.model.columnCount() == 2
        assert "4 satır" in pencere.statusBar().currentMessage()

        csv_out = tmp_path / "kayit.csv"
        xlsx_out = tmp_path / "kayit.xlsx"
        pencere.save_data(str(csv_out))
        pencere.save_data(str(xlsx_out))
        assert csv_out.exists() and xlsx_out.exists()

        # Excel yeniden açma
        pencere.open_file(str(xlsx_out))
        assert pencere.model.rowCount() == 4

    def test_ornek_veri_seti_yukleme(self, pencere):
        pencere.load_sample_dataset("bolunmus_parsel")
        assert pencere.model.rowCount() == 36
        assert "verim" in pencere.df.columns

    def test_veri_acma_hatali_dosya(self, pencere, tmp_path):
        with pytest.raises(ValueError):
            pencere.open_file(str(tmp_path / "yok.csv"), sessiz=True)

    def test_tema_gecisi(self, pencere):
        pencere.tema_uygula("koyu")
        assert "QMainWindow" in pencere.styleSheet()
        assert pencere._tema == "koyu"
        pencere.tema_uygula("açık")
        assert pencere._tema == "açık"


class TestAnalizVeDonusumAkisi:
    def test_analiz_uc_tan_uca_ve_disa_aktar(self, pencere, tmp_path, monkeypatch):
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY
        pencere.open_file(_csv(tmp_path))
        spec = next(s for s in REGISTRY if s.key == "betimsel")
        monkeypatch.setattr(AnalysisDialog, "exec", lambda self: 1)
        monkeypatch.setattr(AnalysisDialog, "degerler", lambda self: {"kolonlar": "x"})
        pencere.analiz_calistir(spec)
        assert "count" in pencere.sonuc_paneli.toPlainText()

        for ext in (".txt", ".md", ".html"):
            hedef = tmp_path / f"rapor{ext}"
            pencere.export_results(str(hedef))
            assert hedef.exists() and hedef.stat().st_size > 20

    def test_donusum_ve_geri_al(self, pencere, tmp_path, monkeypatch):
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY
        pencere.open_file(_csv(tmp_path))
        spec = next(s for s in REGISTRY if s.key == "compute")
        monkeypatch.setattr(AnalysisDialog, "exec", lambda self: 1)
        monkeypatch.setattr(
            AnalysisDialog, "degerler",
            lambda self: {"yeni_sutun": "x2", "ifade": "x * 2"},
        )
        pencere.analiz_calistir(spec)
        assert "x2" in pencere.df.columns
        assert pencere.geri_al_eylem.isEnabled()

        pencere.undo_dataframe()
        assert "x2" not in pencere.df.columns
        assert not pencere.geri_al_eylem.isEnabled()

    def test_verisiz_analiz_uyarisi_ve_verisiz_arac(self, pencere, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY

        monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: None))
        spec_veri = next(s for s in REGISTRY if s.key == "betimsel")
        pencere.analiz_calistir(spec_veri)
        assert pencere.sonuc_paneli.toPlainText() == ""

        # requires_data=False araç veri olmadan da çalışmalı
        spec_guc = next(s for s in REGISTRY if s.key == "sample_size")
        monkeypatch.setattr(AnalysisDialog, "exec", lambda self: 1)
        monkeypatch.setattr(
            AnalysisDialog, "degerler",
            lambda self: {"fark": 1.0, "std": 2.0, "alpha": 0.05, "guc": 0.80},
        )
        pencere.analiz_calistir(spec_guc)
        assert "63" in pencere.sonuc_paneli.toPlainText()


class TestGrafikEntegrasyon:
    def test_grafik_sekmesi_panel(self, pencere):
        from agrista.gui.chart_view import ChartPanel
        assert isinstance(pencere.grafik_paneli, ChartPanel)

    def test_veri_acilinca_panel_guncellenir(self, pencere, tmp_path):
        pencere.open_file(_csv(tmp_path))
        assert pencere.grafik_paneli.df is pencere.df
        assert pencere.grafik_paneli._alan_kutulari["degisken"].count() == 2


class TestGuncellemeMenusu:
    def test_denetim_ag_hatasi_bilgisi(self, pencere, monkeypatch):
        from PySide6.QtWidgets import QMessageBox
        import agrista.gui.updater as up
        mesajlar = []
        monkeypatch.setattr(up, "check_update", lambda *a, **k: None)
        monkeypatch.setattr(
            QMessageBox, "information",
            staticmethod(lambda ebeveyn, baslik, metin: mesajlar.append(metin)),
        )
        pencere._guncelleme_denetle()
        assert any("denetim" in m.lower() or "denetle" in m.lower() for m in mesajlar)

    def test_denetim_yeni_surum_tarayici_acar(self, pencere, monkeypatch):
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtWidgets import QMessageBox
        import agrista.gui.updater as up

        acilan_url = []
        monkeypatch.setattr(
            up, "check_update",
            lambda *a, **k: {
                "en_yeni": "9.9.9",
                "notes": "yeni not",
                "url": {},
                "platform_url": "https://example.org/Agrista.dmg",
                "guncelleme_var": True,
            },
        )
        monkeypatch.setattr(
            QDesktopServices, "openUrl",
            staticmethod(lambda url: acilan_url.append(url.toString()) or True),
        )

        # İlk butonu ("İndirme Sayfasını Aç") tıklanmış gibi simüle et
        def sahte_exec(self):
            self._clicked = self.buttons()[0]
            return 0

        monkeypatch.setattr(QMessageBox, "exec", sahte_exec)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: getattr(self, "_clicked", None))
        pencere._guncelleme_denetle()
        assert acilan_url == ["https://example.org/Agrista.dmg"]


class TestGuiV11Features:
    def test_language_toggle_provenance_and_guardrail_in_window(self, pencere, tmp_path, monkeypatch):
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import get_spec

        pencere.load_sample_dataset("bolunmus_parsel")

        # İngilizce geçiş
        pencere.dil_uygula("en")
        basliklar = [a.text() for a in pencere.menuBar().actions()]
        assert basliklar[0] == "📁 File"
        assert basliklar[4] == "🌾 Agricultural Sciences"
        assert pencere.sekmeler.tabText(0) == "Results"
        assert pencere.sekmeler.tabText(1) == "Charts"
        assert len(pencere.df) == 36

        # Parametrik analiz -> assumption_guardrail sonuç başında ve İngilizce görünmeli
        spec = get_spec("split_plot")
        monkeypatch.setattr(AnalysisDialog, "exec", lambda self: 1)
        monkeypatch.setattr(
            AnalysisDialog,
            "degerler",
            lambda self: {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"},
        )
        pencere.analiz_calistir(spec)
        metin = pencere.sonuc_paneli.toPlainText()
        assert "assumption_guardrail:" in metin
        assert "Shapiro-Wilk" in metin

        # Tekrarlanabilir paket dışa aktarımı
        out = pencere.export_reproducible_bundle(str(tmp_path / "out_bundle"))
        assert out["active_steps"] == 1
        assert (tmp_path / "out_bundle" / "reproduce.py").exists()

        # Türkçeye geri dönüş
        pencere.dil_uygula("tr")
        assert [a.text() for a in pencere.menuBar().actions()][0] == "📁 Dosya"

    def test_analysis_dialog_english_labels(self, qtbot):
        from PySide6.QtWidgets import QLabel
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.i18n import t
        from agrista.gui.registry import get_spec

        df = pd.DataFrame({
            "verim": [10.0, 12.0, 11.5, 13.0],
            "grup": ["A", "A", "B", "B"],
        })
        spec = get_spec("anova_tukey")
        dlg = AnalysisDialog(spec, df, lang="en")
        qtbot.addWidget(dlg)

        assert dlg.windowTitle() == "One-Way ANOVA + Tukey HSD"
        label_texts = [lbl.text() for lbl in dlg.findChildren(QLabel)]
        expected = [t(p.label, "en") + ":" for p in spec.params]
        for exp in expected:
            assert exp in label_texts
            assert exp != spec.params[expected.index(exp)].label + ":"

    def test_chart_panel_localizes_title_in_english(self, pencere):
        pencere.dil_uygula("en")
        pencere.load_sample_dataset("bolunmus_parsel")
        fig = pencere.grafik_paneli.uret(
            "Kutu Grafiği", {"grup": "sulama", "yanit": "verim"}, theme="yayin",
        )
        assert fig.axes[0].get_title() == "Boxplot"
