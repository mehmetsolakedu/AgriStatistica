"""Agrista GUI analiz diyaloğu — parametre şemasından otomatik form."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


from agrista.gui.i18n import t


class AnalysisDialog(QDialog):
    """AnalysisSpec parametrelerinden üretilen girdi formu."""

    def __init__(self, spec, df, parent=None, lang: str = "tr"):
        super().__init__(parent)
        self.spec = spec
        self.df = df
        self._lang = lang
        self.setWindowTitle(t(spec.label, lang))
        self.setMinimumWidth(460)
        self._alanlar = {}
        form = QFormLayout(self)
        for prm in spec.params:
            form.addRow(t(prm.label, self._lang) + ":", self._alan_kur(prm))
        dugmeler = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        ok_btn = dugmeler.button(QDialogButtonBox.Ok)
        if ok_btn is not None:
            ok_btn.setText(t("Çalıştır", lang))
        cancel_btn = dugmeler.button(QDialogButtonBox.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText(t("İptal", lang))
        dugmeler.accepted.connect(self.accept)
        dugmeler.rejected.connect(self.reject)
        form.addRow(dugmeler)

    def _alan_kur(self, prm):
        if prm.kind == "column":
            kutu = QComboBox()
            if not prm.required:
                kutu.addItem("")
            kutu.addItems([str(c) for c in self.df.columns])
            if prm.default is not None:
                kutu.setCurrentText(str(prm.default))
            widget = kutu
        elif prm.kind == "columns":
            kapsayici = QWidget()
            duzen = QVBoxLayout(kapsayici)
            duzen.setContentsMargins(0, 0, 0, 0)
            liste = QListWidget()
            liste.setMaximumHeight(120)
            secili_set = {
                c.strip() for c in str(prm.default or "").split(",") if c.strip()
            }
            for col in self.df.columns:
                ad = str(col)
                oge = QListWidgetItem(ad)
                oge.setFlags(oge.flags() | Qt.ItemIsUserCheckable)
                oge.setCheckState(
                    Qt.Checked if ad in secili_set else Qt.Unchecked
                )
                liste.addItem(oge)
            btn_satir = QHBoxLayout()
            btn_tumu = QPushButton(t("Tümünü Seç", self._lang))
            btn_temizle = QPushButton(t("Temizle", self._lang))
            btn_tumu.clicked.connect(
                lambda: self._hepsini_isaretle(liste, Qt.Checked)
            )
            btn_temizle.clicked.connect(
                lambda: self._hepsini_isaretle(liste, Qt.Unchecked)
            )
            btn_satir.addWidget(btn_tumu)
            btn_satir.addWidget(btn_temizle)
            duzen.addWidget(liste)
            duzen.addLayout(btn_satir)
            self._alanlar[prm.name] = (prm, liste)
            return kapsayici
        elif prm.kind == "numeric":
            kutu = QDoubleSpinBox()
            kutu.setRange(-1e12, 1e12)
            kutu.setDecimals(6)
            kutu.setValue(float(prm.default or 0.0))
            widget = kutu
        elif prm.kind == "int":
            kutu = QSpinBox()
            kutu.setRange(-1000000, 1000000)
            kutu.setValue(int(prm.default if prm.default is not None else 1))
            widget = kutu
        elif prm.kind == "choice":
            kutu = QComboBox()
            kutu.addItems([str(c) for c in prm.choices])
            if prm.default is not None:
                kutu.setCurrentText(str(prm.default))
            widget = kutu
        elif prm.kind == "text":
            widget = QLineEdit(str(prm.default or ""))
        elif prm.kind == "bool":
            kutu = QCheckBox()
            kutu.setChecked(bool(prm.default))
            widget = kutu
        else:
            raise ValueError(f"Bilinmeyen parametre türü: {prm.kind}")
        self._alanlar[prm.name] = (prm, widget)
        return widget

    @staticmethod
    def _hepsini_isaretle(liste: QListWidget, durum):
        for i in range(liste.count()):
            liste.item(i).setCheckState(durum)

    def widget(self, ad: str):
        return self._alanlar[ad][1]

    def degerler(self) -> dict:
        sonuc = {}
        for ad, (prm, widget) in self._alanlar.items():
            if prm.kind in ("column", "choice"):
                sonuc[ad] = widget.currentText()
            elif prm.kind == "columns":
                secilenler = [
                    widget.item(i).text()
                    for i in range(widget.count())
                    if widget.item(i).checkState() == Qt.Checked
                ]
                sonuc[ad] = ",".join(secilenler)
            elif prm.kind == "numeric":
                sonuc[ad] = float(widget.value())
            elif prm.kind == "int":
                sonuc[ad] = int(widget.value())
            elif prm.kind == "text":
                sonuc[ad] = widget.text().strip()
            elif prm.kind == "bool":
                sonuc[ad] = bool(widget.isChecked())
        return sonuc
