# Agrista — Tarımsal İstatistik Yazılımı

Agrista, tarım verilerini yönetmek, istatistiksel analizlerini yapmak ve yayın kalitesinde görselleştirmek için geliştirilmiş Python kütüphanesi, etkileşimli CLI ve PySide6 masaüstü uygulamasıdır.

## Özellikler

- 📊 **Veri Yönetimi**: CSV, Excel (`.xlsx`/`.xls`) ve JSON yükleme/kaydetme; sıralama, birleştirme, ağırlıklandırma, yeniden yapılandırma, karşılaştırma, yinelenen vaka tespiti
- 📈 **İstatistiksel Analiz**: Betimsel istatistik, regresyon (OLS, WLS, 2SLS, multinomial/ordinal lojistik), GLM (tek değişkenli, tekrarlı ölçümler), GEE, GLMM, ANOVA, Tukey/Duncan, parametrik olmayan testler (Mann-Whitney, Kruskal-Wallis, Wilcoxon, Friedman, K-S, Runs, Binom, Cochran Q), özel tablolar, çoklu yanıt frekansları
- 🧮 **Karmaşık Anket Tahminleri**: Taylor doğrusallaştırması ile ağırlıklı ortalama/toplam/oran, tasarım etkisi (DEFF), anket lojistik regresyonu (PSU, tabaka, ağırlık, FPC desteği)
- 🗂️ **Sınıflandırma ve Boyut İndirgeme**: Ayrımsama analizi, TwoStep kümeleme, K-Means, k-NN, MDS, faktör analizi (Varimax), PCA, uyuşum analizi
- ⏳ **Yaşam Analizi**: Kaplan-Meier, log-rank, yaşam tabloları, Cox regresyonu
- 🔮 **Kestirim**: Hareketli ortalama, üstel düzleştirme, Holt-Winters, mevsimsel ayrıştırma, ARIMA
- 📣 **Doğrudan Pazarlama**: RFM segmentasyonu, kampanya testi (control vs package), prospect profilleri
- 🌾 **Tarımsal Modeller**: Verim tahmini, büyüme modelleri (lojistik, Gompertz, monomoleküler, Wood), Monte Carlo risk analizi
- 📉 **Görselleştirme**: 16+ grafik tipi (histogram, kutu, saçılım, violin, ridge, raincloud, pair grid, orman, Bland-Altman, ROC, sağkalım, kontrol, artık, hexbin, yığılmış alan, büyüme eğrisi, eğim, Q-Q/P-P, ısı haritası), 4 tema (`agrista`, `yayin`, `minimal`, `karanlik`), PNG/SVG/PDF/HTML dışa aktarım, Plotly etkileşimli dashboard, Auto-EDA
- 🔬 **Deneysel Tasarım**: RCBD, Latin kare, faktöriyel ve **Bölünmüş Parseller (Split-Plot)** tasarım üretimi ve iki katmanlı varyans analizi + güç/örneklem boyutu hesabı

### Alt Branş Modülleri

| Modül | Branş | İçerik |
|---|---|---|
| `agrista.experimental` | Deneysel Tasarım | RCBD, Latin kare, faktöriyel, **Bölünmüş Parseller (Split-Plot ANOVA)**, örneklem boyutu hesabı |
| `agrista.protection` | Bitki Koruma | Probit doz-yanıt (LC50), log-logistik (GR50), Abbott etkinliği, AUDPC, hastalık ilerleme eğrileri |
| `agrista.genetics` | Tarla Bitkileri / Islah | Yol analizi, PCA, kümeleme, Mahalanobis D², kalıtım derecesi, AMMI, GGE biplot, Finlay-Wilkinson stabilite |
| `agrista.engineering` | Tarım Makineleri | RSM (CCD, Box-Behnken), optimum bulma, Taguchi L9, S/N oranı |
| `agrista.animal` | Zootekni | Karışık modeller (LMM), Wood laktasyon eğrisi, laktasyon özeti |
| `agrista.sensory` | Bahçe Bitkileri | Kendall W uyum, hedonik özet + Friedman, panel ANOVA, Cronbach alfa |
| `agrista.spatial` | Toprak Bilimi | Deneysel yarıvaryogram, teorik varyogram uydurma (spherical/exponential/gaussian), IDW, **Ordinary Kriging** |
| `agrista.economics` | Tarım Ekonomisi | DEA (CCR/BCC), **Stokastik Sınır Analizi (SFA — yarı-normal MLE + Battese-Coelli etkinlik)**, logit/probit benimseme, kısmi bütçe |

## Kurulum

```bash
# Çekirdek kütüphane + CLI
pip install -e .

# Masaüstü uygulaması (PySide6-Essentials ile hafif GUI kurulumu)
pip install -e ".[gui]"

# Geliştirme ve tam test paketi (GUI dahil)
pip install -e ".[gui-dev,dev]"
```

## Masaüstü Uygulaması (`agrista-gui`)

```bash
agrista-gui
```

Masaüstü uygulaması özellikleri (v1.1.0):
- **8 temiz üst menü & `TR / EN` dil geçişi**: `Dosya/File`, `Veri/Data`, `Dönüşüm/Transform`, `Analiz/Analyze`, `Tarım Branşları/Agricultural Sciences`, `Grafikler/Charts`, `Görünüm/View`, `Yardım/Help`
- **107 bağlı analiz, dönüşüm, veri yönetimi ve tarım branş aracı**: otomatik formlar, işaretlenebilir çoklu sütun seçici, veri dönüşümlerinde **Geri Al (Undo)** desteği
- **Click-to-Code Provenance (Tekrarlanabilirlik)**: GUI'deki veri yükleme (SHA-256 doğrulama özetiyle), dönüşüm, analiz ve grafik adımlarını kaydeder; tek tıkla GUI'den bağımsız çalışabilen `reproduce.py` betiği ve ortam/paket sürüm manifestosu (`provenance.json`) dışa aktarır
- **Otomatik Varsayım Bekçisi (Assumption Guardrail)**: Parametrik testlerde (t-testleri, ANOVA, RCBD, Faktöriyel, Split-Plot, OLS) Shapiro-Wilk artık normalliği ve Levene / Breusch-Pagan varyans homojenliği denetimini otomatik ekler; ihlal durumunda uygun parametrik olmayan/sağlam eşdeğer yöntemi önerir
- **Etkileşimli Grafik Paneli**: 16 grafik tipi, 4 bilimsel tema (`agrista`, `yayin`, `minimal`, `karanlik`), dinamik sütun seçiciler, PNG/SVG/PDF/HTML kayıt
- **6 yerleşik örnek tarım veri seti**: tek tıkla açılabilir çiftlik verim, bölünmüş parsel, toprak mekânsal, bitki koruma, genotip×çevre (AMMI/GGE) ve tarım ekonomisi (SFA/DEA) verileri
- **Dışa aktarım & raporlama**: CSV/Excel veri kaydetme, TXT/Markdown/HTML sonuç dışa aktarma, tek tıkla Plotly Dashboard ve Auto-EDA HTML raporu
- **Açık / Koyu tema** ve uygulama içi sürüm güncelleme denetimi (tarayıcıda doğrudan indirme bağlantısı)

### Sayısal Referans Doğrulama

```bash
python benchmarks/verify_reference.py
```

11 çekirdek tarımsal istatistik ve tekrarlanabilirlik yönteminin bağımsız analitik/referans sonuçlarıyla karşılaştırması [benchmarks/verification_table.md](benchmarks/verification_table.md) ve [benchmarks/verification_results.json](benchmarks/verification_results.json) dosyalarında üretilir.

**Kurulum Paketleri:** [GitHub Releases](https://github.com/mehmetsolakedu/AgriStatistica/releases/latest) — macOS (`.dmg`) ve Windows (`Setup.exe`).

## Python API Kullanımı

```python
import agrista as ag
from agrista.experimental import split_plot_anova
from agrista.spatial import ordinary_kriging
from agrista.economics import stochastic_frontier

# Veri yükleme
data = ag.load_csv("veriler.csv")

# Betimsel istatistik ve çoklu regresyon
print(ag.descriptive_stats(data.dataframe))
model = ag.multiple_regression(data.dataframe, target="verim", predictors=["sulama", "gubre"])

# Bölünmüş parseller (Split-Plot ANOVA)
sp = split_plot_anova(df_tarla, "verim", "blok", "sulama", "cesit")

# Toprak bilimi — Ordinary Kriging
kr = ordinary_kriging(kx, ky, ph, gx, gy, model="spherical")

# Tarım ekonomisi — Stokastik Sınır Analizi (SFA)
sfa = stochastic_frontier(df_isletme, "cikti_tl", ["emek", "sermaye", "arazi"])
```

## Komut Satırı (CLI) Kullanımı

```bash
agrista            # Etkileşimli 21 kategorili ana menü
agrista menu       # Aynı menü açıkça başlatılır

# Tek atımlık alt komutlar (betik/otomasyon için)
agrista info veriler.csv
agrista describe veriler.csv
agrista frequencies veriler.csv --kolonlar urun,bolge
agrista crosstabs veriler.csv --satir grup --sutun yanit
agrista onesample veriler.csv --kolon verim --deger 5.0
agrista ttest grup1.csv grup2.csv
agrista paired veriler.csv --once olcum1 --sonra olcum2
agrista corr veriler.csv --method spearman
agrista tukey veriler.csv --yanit verim --grup uygulama
agrista glm veriler.csv --yanit verim --faktorler grup
agrista gee panel.csv --yanit y --degiskenler x --grup isletme
agrista glmm veriler.csv --yanit verim --sabitler gubre --grup parsel
agrista svymean anket.csv --degisken gelir --agirlik w --psu psu
agrista svyratio anket.csv --pay harcama --payda gelir --psu psu
agrista svylogit anket.csv --yanit yanit --degiskenler gelir,yas --psu psu --agirlik w
agrista audpc hastalik.csv
agrista dea girdi.csv cikti.csv --model BCC
agrista splitplot tarla.csv --yanit verim --blok blok --ana sulama --alt cesit
agrista kriging toprak.csv --x coord_x --y coord_y --deger toprak_ph --model spherical
agrista sfa isletmeler.csv --cikti cikti_tl --girdiler emek,sermaye,arazi
agrista plot veri.csv --tip scatter --x sulama --y verim --cikti s.png
agrista dashboard veri.csv
agrista autoeda veri.csv
```

## Lisans

MIT

## Araştırma Logları

- [Alt Branşlara Göre İstatistiksel Yöntemler Literatür Araştırması](docs/01_ALT_BRANS_ISTATISTIK_LITERATUR_LOG.md)
- [Premium Program Menü Yapısı Envanteri](docs/02_PREMIUM_PROGRAM_MENU_YAPISI_LOG.md)
