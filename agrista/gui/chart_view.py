"""Agrista GUI grafik paneli — etkileşimli denetimler + gömülü matplotlib canvas."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from agrista.gui.i18n import t
from agrista.viz import AgristaPlotter
from agrista.viz.themes import THEMES


def _bar_ortalama(plotter, df, d):
    say = df.groupby(d["kategori"], observed=True)[d["deger"]].mean()
    return plotter.bar_chart(
        [str(k) for k in say.index],
        list(say.values),
        xlabel=d["kategori"],
        ylabel=f"Ortalama {d['deger']}",
    )


def _pasta_toplam(plotter, df, d):
    say = df.groupby(d["kategori"], observed=True)[d["deger"]].sum()
    return plotter.pie_chart([str(k) for k in say.index], list(say.values))


ALAN_ETIKETLERI = {
    "degisken": "Değişken",
    "grup": "Grup",
    "yanit": "Yanıt",
    "x": "X Ekseni",
    "y": "Y Ekseni",
    "kategori": "Kategori",
    "deger": "Değer",
    "gercek": "Gerçek (0/1)",
    "skor": "Skor",
    "zaman": "Zaman",
    "olay": "Olay (0/1)",
}

CHART_TYPES = {
    "Histogram": {
        "alanlar": ["degisken"],
        "ciz": lambda p, df, d: p.histogram(df[d["degisken"]].dropna()),
    },
    "Kutu Grafiği": {
        "alanlar": ["grup", "yanit"],
        "ciz": lambda p, df, d: p.boxplot(df, d["grup"], d["yanit"]),
    },
    "Saçılım": {
        "alanlar": ["x", "y"],
        "ciz": lambda p, df, d: p.scatter(df[d["x"]], df[d["y"]]),
    },
    "Violin": {
        "alanlar": ["grup", "yanit"],
        "ciz": lambda p, df, d: p.violin_plot(df, x_col=d["grup"], y_col=d["yanit"]),
    },
    "Raincloud": {
        "alanlar": ["grup", "yanit"],
        "ciz": lambda p, df, d: p.raincloud_plot(df, y_col=d["yanit"], group_col=d["grup"]),
    },
    "Ridge": {
        "alanlar": ["grup", "yanit"],
        "ciz": lambda p, df, d: p.ridge_plot(df, value_col=d["yanit"], group_col=d["grup"]),
    },
    "Çubuk (ortalama)": {
        "alanlar": ["kategori", "deger"],
        "ciz": _bar_ortalama,
    },
    "Çizgi": {
        "alanlar": ["x", "y"],
        "ciz": lambda p, df, d: p.line_chart(list(df[d["x"]]), list(df[d["y"]])),
    },
    "Pasta": {
        "alanlar": ["kategori", "deger"],
        "ciz": _pasta_toplam,
    },
    "Q-Q": {
        "alanlar": ["degisken"],
        "ciz": lambda p, df, d: p.qq_plot(df[d["degisken"]].dropna()),
    },
    "Korelasyon Isı Haritası": {
        "alanlar": [],
        "ciz": lambda p, df, d: p.correlation_heatmap(df),
    },
    "Hata Çubuğu": {
        "alanlar": ["grup", "yanit"],
        "ciz": lambda p, df, d: p.error_bar(df, d["grup"], d["yanit"]),
    },
    "Hexbin Yoğunluk": {
        "alanlar": ["x", "y"],
        "ciz": lambda p, df, d: p.hexbin_plot(df[d["x"]], df[d["y"]]),
    },
    "Bland-Altman": {
        "alanlar": ["x", "y"],
        "ciz": lambda p, df, d: p.bland_altman_plot(df[d["x"]], df[d["y"]]),
    },
    "ROC Eğrisi": {
        "alanlar": ["gercek", "skor"],
        "ciz": lambda p, df, d: p.roc_plot(df[d["gercek"]], df[d["skor"]]),
    },
    "Sağkalım (KM)": {
        "alanlar": ["zaman", "olay"],
        "ciz": lambda p, df, d: p.survival_plot(df[d["zaman"]], df[d["olay"]]),
    },
}


class ChartPanel(QWidget):
    """Etkileşimli grafik tipi/sütun/tema seçimi + gömülü canvas."""

    def __init__(self, df=None, parent=None, lang: str = "tr", on_chart_generated=None):
        super().__init__(parent)
        self.df = df
        self._lang = lang
        self._on_chart_generated = on_chart_generated
        self.plotter = AgristaPlotter()
        self._son_figur = None
        self._alan_kutulari: dict[str, QComboBox] = {}

        duzen = QVBoxLayout(self)

        ust = QHBoxLayout()
        self._grafik_lbl = QLabel(t("Grafik:", lang))
        ust.addWidget(self._grafik_lbl)
        self.tip_secici = QComboBox()
        self._tipleri_doldur()
        self.tip_secici.currentIndexChanged.connect(self._alanlari_yenile)
        ust.addWidget(self.tip_secici, stretch=2)

        self._tema_lbl = QLabel(t("Tema:", lang))
        ust.addWidget(self._tema_lbl)
        self.tema_secici = QComboBox()
        self.tema_secici.addItems(list(THEMES.keys()))
        ust.addWidget(self.tema_secici, stretch=1)

        self.uret_btn = QPushButton(t("Grafik Üret", lang))
        self.uret_btn.clicked.connect(self._ui_uret)
        ust.addWidget(self.uret_btn)

        self.kaydet_btn = QPushButton(t("Kaydet…", lang))
        self.kaydet_btn.setEnabled(False)
        self.kaydet_btn.clicked.connect(self._ui_kaydet)
        ust.addWidget(self.kaydet_btn)
        duzen.addLayout(ust)

        self._alan_satiri_widget = QWidget()
        self._alan_satiri = QHBoxLayout(self._alan_satiri_widget)
        self._alan_satiri.setContentsMargins(0, 2, 0, 2)
        duzen.addWidget(self._alan_satiri_widget)

        self.bilgi = QLabel(
            t("Bir grafik tipi seçin, sütunları belirleyin ve Grafik Üret'e tıklayın.", lang)
        )
        duzen.addWidget(self.bilgi)

        self.canvas = FigureCanvasQTAgg(Figure(figsize=(8, 5)))
        duzen.addWidget(self.canvas, stretch=1)

        self._alanlari_yenile()

    def _tipleri_doldur(self):
        secili = self.aktif_tip() if self.tip_secici.count() else None
        self.tip_secici.blockSignals(True)
        self.tip_secici.clear()
        for key in CHART_TYPES:
            self.tip_secici.addItem(t(key, self._lang), key)
        if secili:
            idx = self.tip_secici.findData(secili)
            if idx >= 0:
                self.tip_secici.setCurrentIndex(idx)
        self.tip_secici.blockSignals(False)

    def aktif_tip(self) -> str:
        veri = self.tip_secici.currentData()
        return veri if veri in CHART_TYPES else self.tip_secici.currentText()

    def set_language(self, lang: str):
        self._lang = lang
        self._grafik_lbl.setText(t("Grafik:", lang))
        self._tema_lbl.setText(t("Tema:", lang))
        self.uret_btn.setText(t("Grafik Üret", lang))
        self.kaydet_btn.setText(t("Kaydet…", lang))
        self._tipleri_doldur()
        self._alanlari_yenile()

    def _alanlari_yenile(self, *_args):
        while self._alan_satiri.count():
            oge = self._alan_satiri.takeAt(0)
            w = oge.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._alan_kutulari.clear()

        tip = self.aktif_tip()
        spec = CHART_TYPES.get(tip, {"alanlar": []})
        kolonlar = [str(c) for c in self.df.columns] if self.df is not None else []
        if not spec["alanlar"]:
            self._alan_satiri.addWidget(
                QLabel(t("Bu grafik tüm sayısal sütunları otomatik kullanır.", self._lang))
            )
            return

        for i, alan in enumerate(spec["alanlar"]):
            etiket = t(ALAN_ETIKETLERI.get(alan, alan.capitalize()), self._lang)
            self._alan_satiri.addWidget(QLabel(f"{etiket}:"))
            kutu = QComboBox()
            kutu.addItems(kolonlar)
            if kolonlar and i < len(kolonlar):
                kutu.setCurrentIndex(i)
            self._alan_satiri.addWidget(kutu, stretch=1)
            self._alan_kutulari[alan] = kutu

    def set_dataframe(self, df):
        self.df = df
        self._alanlari_yenile()

    def secili_degerler(self) -> dict:
        return {alan: kutu.currentText() for alan, kutu in self._alan_kutulari.items()}

    def _ui_uret(self):
        tip = self.aktif_tip()
        try:
            self.uret(tip, self.secili_degerler(), theme=self.tema_secici.currentText())
        except Exception as exc:
            QMessageBox.warning(self, "Grafik Hatası", str(exc))

    def _ui_kaydet(self):
        yol, _ = QFileDialog.getSaveFileName(
            self,
            t("Grafiği Kaydet…", self._lang),
            "agrista_grafik.png",
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf);;HTML (*.html)",
        )
        if not yol:
            return
        try:
            self.kaydet(yol)
            self.bilgi.setText(f"{t('Kaydet…', self._lang)}: {yol}")
        except Exception as exc:
            QMessageBox.critical(self, "Kayıt Hatası", str(exc))

    def uret(self, tip: str, degerler: dict, theme: str = None) -> Figure:
        """Grafik üretir, canvas'a çizer ve figürü döndürür."""
        if tip not in CHART_TYPES:
            raise ValueError(f"Bilinmeyen grafik tipi: {tip}")
        if self.df is None or self.df.empty:
            raise ValueError("Grafik için önce veri yükleyin")
        spec = CHART_TYPES[tip]
        eksik = [a for a in spec["alanlar"] if not degerler.get(a)]
        if eksik:
            raise ValueError(f"Eksik alanlar: {eksik}")
        if theme is not None and theme != self.plotter.theme:
            self.plotter = AgristaPlotter(theme=theme)
        eski = self._son_figur
        fig = spec["ciz"](self.plotter, self.df, degerler)
        if self._lang == "en" and fig.axes and fig.axes[0].get_title():
            fig.axes[0].set_title(t(tip, "en"))
        self._son_figur = fig
        w_px, h_px = self.canvas.width(), self.canvas.height()
        if w_px > 120 and h_px > 120:
            dpi = float(fig.get_dpi() or 100.0)
            fig.set_size_inches(w_px / dpi, h_px / dpi, forward=False)
            try:
                fig.tight_layout()
            except Exception:
                pass
        self.canvas.figure = fig
        self.canvas.draw()
        if eski is not None and eski is not fig:
            plt.close(eski)
        self.kaydet_btn.setEnabled(True)
        gosterim = t(tip, self._lang)
        self.bilgi.setText(
            f"{gosterim} ({self.plotter.theme})."
            if self._lang == "en"
            else f"{gosterim} grafiği üretildi (tema: {self.plotter.theme})."
        )
        if self._on_chart_generated is not None:
            self._on_chart_generated(tip, degerler, self.plotter.theme)
        return fig

    def kaydet(self, path: str):
        """Son üretilen grafiği dosyaya kaydeder (PNG/SVG/PDF/HTML)."""
        if self._son_figur is None:
            raise ValueError("Kaydedilecek grafik yok")
        if str(path).lower().endswith(".html"):
            self.plotter.export_html(self._son_figur, path)
        else:
            self.plotter.save(path, fig=self._son_figur)
