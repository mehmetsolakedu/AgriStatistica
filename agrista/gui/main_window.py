"""Agrista GUI ana pencere — 8 menü, TR/EN dil, varsayım bekçisi ve Click-to-Code provenance."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableView,
    QTextEdit,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from agrista import __version__
from agrista.analysis.assumptions import check_parametric_assumptions
from agrista.data import AgristaData, load_csv, load_excel, load_json
from agrista.gui.analysis_dialog import AnalysisDialog
from agrista.gui.chart_view import ChartPanel
from agrista.gui.data_model import DataFrameModel
from agrista.gui.i18n import t
from agrista.gui.provenance import SessionProvenance
from agrista.gui.registry import (
    M_ANALIZ,
    M_DONUSUM,
    M_TARIM,
    M_VERI,
    REGISTRY,
    format_result,
)
from agrista.gui.sample_datasets import SAMPLE_DATASETS
from agrista.gui.theme import tema_qss

RELEASES_URL = "https://github.com/mehmetsolakedu/AgriStatistica/releases/latest"


class MainWindow(QMainWindow):
    """Agrista masaüstü ana penceresi."""

    def __init__(self, lang: str = "tr"):
        super().__init__()
        self._tema = "açık"
        self._lang = lang if lang in ("tr", "en") else "tr"
        self.setWindowTitle(
            f"Agrista v{__version__} — {t('Tarımsal İstatistik Yazılımı', self._lang)}"
        )
        self.resize(1280, 800)
        self.df = pd.DataFrame()
        self._df_history: list[pd.DataFrame] = []
        self._son_rapor_baslik = ""
        self._son_rapor_metin = ""
        self._arac_cubugu = None
        self.provenance = SessionProvenance()

        self.model = DataFrameModel()
        self.tablo = QTableView()
        self.tablo.setModel(self.model)
        self.tablo.setAlternatingRowColors(True)

        sonuc_kapsayici = QWidget()
        sonuc_duzen = QVBoxLayout(sonuc_kapsayici)
        sonuc_duzen.setContentsMargins(6, 6, 6, 6)
        sonuc_arac = QHBoxLayout()
        self.kopyala_btn = QPushButton(t("Kopyala", self._lang))
        self.kopyala_btn.clicked.connect(self._sonuc_kopyala)
        self.disa_aktar_btn = QPushButton(t("Dışa Aktar…", self._lang))
        self.disa_aktar_btn.clicked.connect(self._sonuc_disa_aktar_dialog)
        self.temizle_btn = QPushButton(t("Temizle", self._lang))
        self.temizle_btn.clicked.connect(self._sonuc_temizle)
        sonuc_arac.addWidget(self.kopyala_btn)
        sonuc_arac.addWidget(self.disa_aktar_btn)
        sonuc_arac.addWidget(self.temizle_btn)
        sonuc_arac.addStretch(1)
        sonuc_duzen.addLayout(sonuc_arac)

        self.sonuc_paneli = QTextEdit()
        self.sonuc_paneli.setReadOnly(True)
        mono = QFont("Menlo")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(11)
        self.sonuc_paneli.setFont(mono)
        sonuc_duzen.addWidget(self.sonuc_paneli, stretch=1)

        self.grafik_paneli = ChartPanel(
            lang=self._lang,
            on_chart_generated=self.provenance.record_chart,
        )
        self.sekmeler = QTabWidget()
        self.sekmeler.addTab(sonuc_kapsayici, t("Sonuçlar", self._lang))
        self.sekmeler.addTab(self.grafik_paneli, t("Grafik", self._lang))

        bolucu = QSplitter(Qt.Horizontal)
        bolucu.addWidget(self.tablo)
        bolucu.addWidget(self.sekmeler)
        bolucu.setStretchFactor(0, 3)
        bolucu.setStretchFactor(1, 2)
        self.setCentralWidget(bolucu)

        self._menu_kur()
        self._arac_cubugu_kur()
        self.statusBar().showMessage(
            t("Hazır — Dosya → Veri Aç veya Örnek Veri Seti Aç ile başlayın", self._lang)
        )
        self.tema_uygula(self._tema)

    # -- menü, araç çubuğu & dil --------------------------------------
    def _tr(self, metin: str) -> str:
        return t(metin, self._lang)

    def _menu_kur(self):
        bar = self.menuBar()
        bar.clear()
        self._menuler = []

        def _ekle_menu(baslik: str, ebeveyn=None) -> QMenu:
            hedef = bar if ebeveyn is None else ebeveyn
            menu = QMenu(self._tr(baslik), hedef)
            self._menuler.append(menu)
            hedef.addMenu(menu)
            return menu

        # 1. Dosya
        dosya = _ekle_menu("📁 Dosya")
        dosya.addAction(self._tr("Veri Aç…"), self._veri_ac_dialog)
        ornek_menu = _ekle_menu("Örnek Veri Seti Aç", dosya)
        for anahtar, (etiket, _) in SAMPLE_DATASETS.items():
            ornek_menu.addAction(
                self._tr(etiket), lambda k=anahtar: self.load_sample_dataset(k)
            )
        dosya.addSeparator()
        dosya.addAction(self._tr("Veriyi Kaydet (CSV / Excel)…"), self._veri_kaydet_dialog)
        dosya.addAction(
            self._tr("Sonuçları Dışa Aktar (TXT / MD / HTML)…"),
            self._sonuc_disa_aktar_dialog,
        )
        dosya.addAction(
            self._tr("Tekrarlanabilir Betik Dışa Aktar (reproduce.py + JSON)…"),
            self._provenance_disa_aktar_dialog,
        )
        dosya.addAction(self._tr("Grafiği Kaydet…"), self.grafik_paneli._ui_kaydet)
        dosya.addSeparator()
        self.geri_al_eylem = dosya.addAction(
            self._tr("Geri Al (Veri)"), self.undo_dataframe
        )
        self.geri_al_eylem.setEnabled(bool(self._df_history))
        dosya.addSeparator()
        dosya.addAction(self._tr("Güncellemeleri Denetle…"), self._guncelleme_denetle)
        dosya.addSeparator()
        dosya.addAction(self._tr("Çıkış"), self.close)

        # 2-5. Bildirimsel kayıt kategorileri
        ana_kategoriler = [M_VERI, M_DONUSUM, M_ANALIZ, M_TARIM]
        kategori_menuleri = {kat: _ekle_menu(kat) for kat in ana_kategoriler}
        alt_menuler: dict[tuple[str, str], QMenu] = {}

        for spec in REGISTRY:
            ust = kategori_menuleri.get(spec.menu_category)
            if ust is None:
                ust = _ekle_menu(spec.menu_category)
                kategori_menuleri[spec.menu_category] = ust
            hedef_menu = ust
            if spec.submenu:
                anahtar = (spec.menu_category, spec.submenu)
                if anahtar not in alt_menuler:
                    alt_menuler[anahtar] = _ekle_menu(spec.submenu, ust)
                hedef_menu = alt_menuler[anahtar]
            hedef_menu.addAction(
                self._tr(spec.label), lambda s=spec: self.analiz_calistir(s)
            )

        # 6. Grafikler
        grafikler = _ekle_menu("🎨 Grafikler")
        grafikler.addAction(
            self._tr("Grafik Sekmesine Geç"), lambda: self.sekmeler.setCurrentIndex(1)
        )
        grafikler.addSeparator()
        grafikler.addAction(
            self._tr("Etkileşimli Keşif Paneli (HTML Dashboard)…"),
            self._dashboard_olustur_dialog,
        )
        grafikler.addAction(
            self._tr("Otomatik Keşif Raporu (Auto-EDA HTML)…"),
            self._autoeda_olustur_dialog,
        )

        # 7. Görünüm
        gorunum = _ekle_menu("👁 Görünüm")
        gorunum.addAction(self._tr("Açık Tema"), lambda: self.tema_uygula("açık"))
        gorunum.addAction(self._tr("Koyu Tema"), lambda: self.tema_uygula("koyu"))
        gorunum.addSeparator()
        gorunum.addAction(self._tr("Dil: Türkçe"), lambda: self.dil_uygula("tr"))
        gorunum.addAction(self._tr("Dil: English"), lambda: self.dil_uygula("en"))
        gorunum.addSeparator()
        gorunum.addAction(self._tr("Sonuçları Temizle"), self._sonuc_temizle)

        # 8. Yardım
        yardim = _ekle_menu("❓ Yardım")
        yardim.addAction(self._tr("Agrista Hakkında"), self._hakkinda_goster)

    def _arac_cubugu_kur(self):
        if self._arac_cubugu is not None:
            self.removeToolBar(self._arac_cubugu)
            self._arac_cubugu.deleteLater()
        arac = QToolBar(self._tr("Hızlı Erişim"), self)
        arac.setMovable(False)
        self.addToolBar(arac)
        arac.addAction(self._tr("Veri Aç"), self._veri_ac_dialog)
        arac.addAction(
            self._tr("Örnek Veri (Çiftlik)"),
            lambda: self.load_sample_dataset("ciftlik_verim"),
        )
        arac.addAction(self._tr("Veriyi Kaydet"), self._veri_kaydet_dialog)
        arac.addAction(self._tr("Betik Dışa Aktar"), self._provenance_disa_aktar_dialog)
        arac.addSeparator()
        arac.addAction(self._tr("Grafik Paneli"), lambda: self.sekmeler.setCurrentIndex(1))
        arac.addAction("Dashboard", self._dashboard_olustur_dialog)
        arac.addAction("Auto-EDA", self._autoeda_olustur_dialog)
        self._arac_cubugu = arac

    def dil_uygula(self, lang: str):
        """Arayüz dilini Türkçe ('tr') veya İngilizce ('en') olarak günceller."""
        if lang not in ("tr", "en"):
            raise ValueError(f"Desteklenmeyen dil: {lang} (tr/en)")
        self._lang = lang
        self.setWindowTitle(
            f"Agrista v{__version__} — {self._tr('Tarımsal İstatistik Yazılımı')}"
        )
        self.sekmeler.setTabText(0, self._tr("Sonuçlar"))
        self.sekmeler.setTabText(1, self._tr("Grafik"))
        self.kopyala_btn.setText(self._tr("Kopyala"))
        self.disa_aktar_btn.setText(self._tr("Dışa Aktar…"))
        self.temizle_btn.setText(self._tr("Temizle"))
        self.grafik_paneli.set_language(lang)
        self._menu_kur()
        self._arac_cubugu_kur()
        if self.df.empty:
            self.statusBar().showMessage(
                self._tr("Hazır — Dosya → Veri Aç veya Örnek Veri Seti Aç ile başlayın")
            )

    # -- veri yükleme / kaydetme / geri al ----------------------------
    def _veri_setini_bagla(self, df: pd.DataFrame, etiket: str, gecmise_ekle: bool = False):
        if gecmise_ekle and not self.df.empty:
            self._df_history.append(self.df.copy())
            self.geri_al_eylem.setEnabled(True)
        self.df = df
        self.model.set_dataframe(self.df)
        self.tablo.resizeColumnsToContents()
        self.grafik_paneli.set_dataframe(self.df)
        eksik = int(self.df.isna().sum().sum())
        if self._lang == "en":
            mesaj = f"{len(self.df)} rows × {self.df.shape[1]} cols (missing: {eksik}) — {etiket}"
        else:
            mesaj = f"{len(self.df)} satır × {self.df.shape[1]} sütun (eksik: {eksik}) — {etiket}"
        self.statusBar().showMessage(mesaj)
        return mesaj

    def _veri_ac_dialog(self):
        yol, _ = QFileDialog.getOpenFileName(
            self,
            self._tr("Veri Aç…"),
            "",
            "Veri dosyaları (*.csv *.xlsx *.xls *.json)",
        )
        if not yol:
            return
        try:
            self.open_file(yol)
        except Exception as exc:
            QMessageBox.critical(self, "Dosya Açma Hatası", str(exc))

    def open_file(self, path: str, sessiz: bool = False):
        """CSV, Excel veya JSON dosyasını yükleyip tabloya bağlar."""
        p = Path(path)
        if not p.exists():
            raise ValueError(f"Dosya bulunamadı: {path}")
        ext = p.suffix.lower()
        if ext == ".csv":
            veri = load_csv(str(p))
        elif ext in (".xlsx", ".xls"):
            veri = load_excel(str(p))
        elif ext == ".json":
            veri = load_json(str(p))
        else:
            raise ValueError(f"Desteklenmeyen uzantı: {p.suffix}")
        self._df_history.clear()
        self.geri_al_eylem.setEnabled(False)
        self.provenance.record_load_file(str(p), veri.dataframe)
        mesaj = self._veri_setini_bagla(veri.dataframe, p.name)
        if not sessiz:
            on_ek = "Loaded data" if self._lang == "en" else "Veri yüklendi"
            self.sonuc_paneli.setPlainText(f"{on_ek}: {mesaj}")

    def load_sample_dataset(self, key: str):
        """Yerleşik örnek tarım veri setini tabloya yükler."""
        if key not in SAMPLE_DATASETS:
            raise ValueError(f"Bilinmeyen örnek veri seti: {key}")
        etiket, uretici = SAMPLE_DATASETS[key]
        df = uretici()
        self._df_history.clear()
        self.geri_al_eylem.setEnabled(False)
        self.provenance.record_load_sample(key, etiket, df)
        mesaj = self._veri_setini_bagla(df, self._tr(etiket))
        on_ek = "Sample dataset loaded" if self._lang == "en" else "Örnek veri seti yüklendi"
        self.sonuc_paneli.setPlainText(f"{on_ek}: {mesaj}")

    def _veri_kaydet_dialog(self):
        if self.df.empty:
            QMessageBox.warning(
                self, self._tr("Veri yok"), self._tr("Kaydedilecek veri bulunamadı.")
            )
            return
        yol, _ = QFileDialog.getSaveFileName(
            self,
            self._tr("Veriyi Kaydet (CSV / Excel)…"),
            "agrista_veri.csv",
            "CSV (*.csv);;Excel (*.xlsx)",
        )
        if not yol:
            return
        try:
            self.save_data(yol)
            self.statusBar().showMessage(f"Veri kaydedildi: {yol}")
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))

    def save_data(self, path: str):
        """Mevcut DataFrame'i CSV veya Excel olarak kaydeder."""
        if self.df.empty:
            raise ValueError("Kaydedilecek veri yok")
        ad = AgristaData(self.df)
        if str(path).lower().endswith((".xlsx", ".xls")):
            ad.export_excel(path)
        else:
            ad.export_csv(path)

    def undo_dataframe(self):
        """Son veri/dönüşüm değişikliğini geri alır."""
        if not self._df_history:
            return
        onceki = self._df_history.pop()
        self.provenance.record_undo()
        self._veri_setini_bagla(onceki, "undo" if self._lang == "en" else "geri alındı", gecmise_ekle=False)
        self.geri_al_eylem.setEnabled(bool(self._df_history))
        self.sonuc_paneli.setPlainText(
            "Last data change undone." if self._lang == "en" else "Son veri değişikliği geri alındı."
        )

    # -- analiz çalıştırma, varsayım bekçisi & dışa aktarma -----------
    def analiz_calistir(self, spec):
        """Kayıtlı analiz/dönüşümü diyalogla çalıştırır, varsayım ve provenance kaydeder."""
        if spec.requires_data and self.df.empty:
            QMessageBox.warning(
                self,
                self._tr("Veri yok"),
                self._tr("Önce Dosya → Veri Aç ile veri yükleyin."),
            )
            return

        if spec.params:
            dlg = AnalysisDialog(spec, self.df, self, lang=self._lang)
            if dlg.exec() != QDialog.Accepted:
                return
            parametreler = dlg.degerler()
        else:
            parametreler = {}

        try:
            sonuc = spec.run(self.df, parametreler)
        except Exception as exc:
            QMessageBox.critical(self, self._tr("Analiz hatası"), str(exc))
            return

        varsayim = check_parametric_assumptions(
            spec.key, self.df, parametreler, lang=self._lang
        )
        self.provenance.record_analysis(
            spec.key,
            spec.label,
            parametreler,
            mutates_df=spec.mutates_df,
            assumptions=varsayim,
        )

        baslik = self._tr(spec.label)
        if spec.mutates_df and isinstance(sonuc, dict) and "dataframe" in sonuc:
            self._veri_setini_bagla(sonuc["dataframe"], baslik, gecmise_ekle=True)
            ozet = sonuc.get("summary", {"durum": "Veri güncellendi"})
            self.sonuc_goster(baslik, ozet)
        else:
            gosterim_sonuc = dict(sonuc) if isinstance(sonuc, dict) else {"sonuc": sonuc}
            if varsayim is not None:
                anahtar = "assumption_guardrail" if self._lang == "en" else "varsayim_denetimi"
                gosterim_sonuc = {anahtar: varsayim, **gosterim_sonuc}
            self.sonuc_goster(baslik, gosterim_sonuc)

    def sonuc_goster(self, baslik: str, sonuc: dict):
        metin = f"{baslik}\n{'=' * len(baslik)}\n\n{format_result(sonuc)}"
        self._son_rapor_baslik = baslik
        self._son_rapor_metin = metin
        self.sonuc_paneli.setPlainText(metin)
        self.sekmeler.setCurrentIndex(0)

    def _sonuc_kopyala(self):
        metin = self.sonuc_paneli.toPlainText()
        if metin:
            QApplication.clipboard().setText(metin)
            self.statusBar().showMessage("Sonuçlar panoya kopyalandı.", 3000)

    def _sonuc_temizle(self):
        self.sonuc_paneli.clear()
        self._son_rapor_baslik = ""
        self._son_rapor_metin = ""

    def _sonuc_disa_aktar_dialog(self):
        metin = self.sonuc_paneli.toPlainText().strip()
        if not metin:
            QMessageBox.information(
                self, self._tr("Sonuç yok"), self._tr("Dışa aktarılacak sonuç yok.")
            )
            return
        yol, _ = QFileDialog.getSaveFileName(
            self,
            self._tr("Sonuçları Dışa Aktar (TXT / MD / HTML)…"),
            "agrista_sonuc.txt",
            "Metin (*.txt);;Markdown (*.md);;HTML (*.html)",
        )
        if not yol:
            return
        try:
            self.export_results(yol)
            self.statusBar().showMessage(f"Sonuçlar dışa aktarıldı: {yol}")
        except Exception as exc:
            QMessageBox.critical(self, "Dışa Aktarım Hatası", str(exc))

    def export_results(self, path: str):
        """Sonuç panelindeki metni TXT, Markdown veya HTML olarak yazar."""
        metin = self.sonuc_paneli.toPlainText()
        if not metin.strip():
            raise ValueError("Dışa aktarılacak sonuç yok")
        p = Path(path)
        ext = p.suffix.lower()
        if ext == ".html":
            baslik = html.escape(self._son_rapor_baslik or "Agrista Analiz Raporu")
            icerik = (
                f"<!DOCTYPE html><html lang='{self._lang}'><head><meta charset='utf-8'>"
                f"<title>{baslik}</title>"
                "<style>body{font-family:sans-serif;max-width:960px;margin:24px auto;"
                "background:#f7f9fa;color:#1b1b1b}pre{background:#fff;padding:16px;"
                "border:1px solid #dfe3e8;border-radius:6px;overflow-x:auto}</style>"
                f"</head><body><h1>{baslik}</h1><pre>{html.escape(metin)}</pre>"
                "</body></html>"
            )
        elif ext == ".md":
            baslik = self._son_rapor_baslik or "Agrista Analiz Raporu"
            icerik = f"# {baslik}\n\n```text\n{metin}\n```\n"
        else:
            icerik = metin
        p.write_text(icerik, encoding="utf-8")

    def _provenance_disa_aktar_dialog(self):
        dizin = QFileDialog.getExistingDirectory(
            self, self._tr("Tekrarlanabilir Betik Dışa Aktar (reproduce.py + JSON)…")
        )
        if not dizin:
            return
        try:
            res = self.export_reproducible_bundle(dizin)
            self.sonuc_goster(
                "Click-to-Code Provenance Bundle" if self._lang == "en" else "Tekrarlanabilir Kanıt Paketi",
                res,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Dışa Aktarım Hatası", str(exc))

    def export_reproducible_bundle(self, output_dir: str) -> dict:
        """Oturum için `reproduce.py` + `provenance.json` paketini dışa aktarır."""
        return self.provenance.export_bundle(output_dir)

    # -- etkileşimli dashboard & auto-eda -----------------------------
    def _dashboard_olustur_dialog(self):
        if self.df.empty:
            QMessageBox.warning(self, self._tr("Veri yok"), self._tr("Önce veri yükleyin."))
            return
        yol, _ = QFileDialog.getSaveFileName(
            self, "Etkileşimli Dashboard Kaydet", "agrista_dashboard.html", "HTML (*.html)"
        )
        if not yol:
            return
        try:
            from agrista.viz.interactive import build_dashboard
            res = build_dashboard(self.df, yol)
            self.sonuc_goster("Etkileşimli Keşif Paneli", res)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(yol).resolve())))
        except Exception as exc:
            QMessageBox.critical(self, "Dashboard Hatası", str(exc))

    def _autoeda_olustur_dialog(self):
        if self.df.empty:
            QMessageBox.warning(self, self._tr("Veri yok"), self._tr("Önce veri yükleyin."))
            return
        dizin = QFileDialog.getExistingDirectory(self, "Auto-EDA Çıktı Klasörü Seç")
        if not dizin:
            return
        try:
            from agrista.viz.auto_eda import auto_eda
            res = auto_eda(self.df, dizin)
            self.sonuc_goster(
                "Otomatik Keşif Raporu (Auto-EDA)",
                {
                    "rapor": res["html_path"],
                    "uretilen_grafik": len(res["figures"]),
                    "oneri_sayisi": len(res["suggestions"]),
                },
            )
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(res["html_path"]).resolve())))
        except Exception as exc:
            QMessageBox.critical(self, "Auto-EDA Hatası", str(exc))

    # -- tema / güncelleme / hakkında ---------------------------------
    def tema_uygula(self, ad: str):
        self._tema = ad
        self.setStyleSheet(tema_qss(ad))

    def _guncelleme_denetle(self):
        from agrista.gui import updater

        bilgi = updater.check_update(__version__)
        if bilgi is None:
            QMessageBox.information(
                self,
                self._tr("Güncellemeler"),
                "Güncelleme denetimi yapılamadı (ağ bağlantısı yok "
                "veya sunucuya erişilemiyor).",
            )
        elif bilgi["guncelleme_var"]:
            indirme_url = bilgi.get("platform_url") or RELEASES_URL
            kutu = QMessageBox(self)
            kutu.setWindowTitle(self._tr("Yeni Sürüm Mevcut"))
            kutu.setIcon(QMessageBox.Information)
            kutu.setText(
                f"Yeni sürüm var: {bilgi['en_yeni']}\n\n"
                f"{bilgi['notes']}\n\nİndirme adresi:\n{indirme_url}"
            )
            indir_btn = kutu.addButton(self._tr("İndirme Sayfasını Aç"), QMessageBox.AcceptRole)
            kutu.addButton(self._tr("Kapat"), QMessageBox.RejectRole)
            kutu.exec()
            if kutu.clickedButton() == indir_btn:
                QDesktopServices.openUrl(QUrl(indirme_url))
        else:
            QMessageBox.information(
                self, self._tr("Güncellemeler"), f"Agrista güncel ({__version__})."
            )

    def _hakkinda_goster(self):
        QMessageBox.about(
            self,
            self._tr("Agrista Hakkında"),
            f"<b>Agrista v{__version__}</b> — {self._tr('Tarımsal İstatistik Yazılımı')}<br><br>"
            f"Bağlı analiz ve işlem sayısı / Registered tools: {len(REGISTRY)}<br>"
            "Click-to-Code Provenance (SHA-256 + reproduce.py) & Automatic Assumption Guardrails.<br>"
            "License: MIT",
        )
