# Agrista (AgriStatistica) — Tarımsal İstatistik Yazılımı

> **[English README (README.md)](README.md)**

**Agrista** (`agrista` Python paketi ve `agrista-gui` masaüstü uygulaması), tarım bilimleri için geliştirilmiş açık kaynaklı, çevrimdışı çalışabilen (offline-first) istatistik yazılımıdır. **107 kayıtlı istatistiksel analiz, veri yönetimi, dönüşüm ve tarım branş aracını** Python API, etkileşimli CLI ve çift dilli (`TR`/`EN`) PySide6 masaüstü arayüzünde birleştirir.

## Öne Çıkan Bilimsel Özellikler

- **Click-to-Code Provenance (`agrista.gui.provenance`):** GUI'de yapılan veri yükleme (SHA-256 doğrulama özetiyle), dönüşüm, analiz ve grafik adımlarını kaydeder; tek tıkla GUI'den bağımsız çalışabilen `reproduce.py` betiği ve ortam/paket sürüm manifestosu (`provenance.json`) dışa aktarır.
- **Otomatik Varsayım Bekçisi (`agrista.analysis.assumptions`):** Parametrik testlerde (t-testleri, ANOVA, RCBD, Faktöriyel, Split-Plot, OLS) Shapiro-Wilk artık normalliği ve Levene / Breusch-Pagan varyans homojenliğini otomatik sınar; ihlal durumunda uygun parametrik olmayan veya dönüşüm alternatifini sonuç başında önerir.
- **8 Tarım Alt Branşı + Çekirdek İstatistik (107 Araç):**
  - `agrista.experimental`: RCBD, Latin kare, faktöriyel, iki katmanlı **Bölünmüş Parseller (Split-Plot ANOVA)**, deneme deseni üretimi, güç/örneklem boyutu.
  - `agrista.protection`: AUDPC, hastalık ilerleme eğrileri, Probit ($LC_{50}$), log-logistik ($GR_{50}$), Abbott etkinliği.
  - `agrista.genetics`: Yol analizi, **AMMI**, **GGE** biplot, Finlay-Wilkinson stabilite, genotip kümeleme, Mahalanobis $D^2$.
  - `agrista.spatial`: Deneysel/teorik yarıvaryogram, IDW, **Ordinary Kriging**.
  - `agrista.economics`: DEA (CCR/BCC), **Stokastik Sınır Analizi (SFA)**, benimseme logit/probit, kısmi bütçe.
  - `agrista.animal`, `agrista.sensory`, `agrista.engineering`: REML karışık modeller, Wood laktasyon eğrisi, hedonik/duyusal panel ANOVA, Kendall $W$, RSM ve Taguchi $S/N$.
  - `agrista.analysis`, `agrista.models`, `agrista.survey`, `agrista.survival`, `agrista.forecasting`: t-testleri, ANOVA + Tukey/Duncan, GLM/GEE/GLMM, parametrik olmayan testler, PCA/Faktör/LDA/TwoStep, Kaplan-Meier/Cox PH, ARIMA/Holt-Winters, ROC/AUC, bootstrap, karmaşık anket Taylor doğrusallaştırması.

## Kurulum

**Hazır Masaüstü Kurulum Paketleri (Python gerektirmez):** [GitHub Releases](https://github.com/mehmetsolakedu/AgriStatistica/releases/latest) (`Agrista-1.2.0-macOS.dmg`, `Agrista-1.2.0-Setup.exe`).

**Python ile kurulum:**
```bash
# Çekirdek kütüphane + CLI
pip install -e .

# PySide6-Essentials masaüstü uygulaması dahil
pip install -e ".[gui]"

# Geliştirme ve tam test paketi
pip install -e ".[gui-dev,dev]"
```

Başlatma:
```bash
agrista-gui   # Masaüstü GUI (Görünüm -> Dil altından TR / EN geçişi)
agrista       # Etkileşimli terminal menüsü
```

## Sayısal Doğrulama ve Makale Vaka Çalışmaları

```bash
python benchmarks/verify_reference.py      # 12/12 referans sayısal doğrulama
python benchmarks/paper_case_studies.py    # 3 klasik tarla denemesi vaka çalışması
pytest tests/ -q                           # 638 birim, GUI ve 107-adaptör testi
```

Ayrıntılı doğrulama tablosu: [benchmarks/verification_table.md](benchmarks/verification_table.md). Tüm yöntem envanteri: [docs/METHODS.md](docs/METHODS.md).

## Lisans ve Atıf

[MIT Lisansı](LICENSE) ile yayımlanır. Kalıcı Zenodo arşivi (v1.2.0): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159626.svg)](https://doi.org/10.5281/zenodo.25159626). Atıf metaverisi için [CITATION.cff](CITATION.cff) dosyasına bakın.
