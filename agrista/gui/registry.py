"""Agrista GUI analiz, dönüşüm ve tarım branş kaydı.

Her AnalysisSpec bir menü öğesini bir fonksiyon adaptörüne bağlar;
formlar parametre şemasından otomatik üretilir.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Param:
    """Analiz parametresi şeması.

    kind: "column" | "columns" | "numeric" | "int" | "choice" | "text" | "bool"
    """

    name: str
    label: str
    kind: str
    required: bool = True
    default: object = None
    choices: tuple = ()


@dataclass
class AnalysisSpec:
    """Bir analiz/dönüşüm öğesinin menü + çalışma tanımı."""

    key: str
    menu_category: str
    label: str
    run: Callable[[pd.DataFrame, dict], dict]
    params: list = field(default_factory=list)
    submenu: str = ""
    mutates_df: bool = False
    requires_data: bool = True


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------


def _kolonlar(p: dict, anahtar: str) -> list:
    ham = p.get(anahtar)
    if ham is None or ham == "":
        return []
    if isinstance(ham, (list, tuple)):
        return [str(c).strip() for c in ham if str(c).strip()]
    return [c.strip() for c in str(ham).split(",") if c.strip()]


def _sutun_dogrula(df: pd.DataFrame, adlar: list) -> None:
    eksik = [c for c in adlar if c not in df.columns]
    if eksik:
        raise ValueError(f"Sütun bulunamadı: {', '.join(eksik)}")


def _iki_grup_bol(df: pd.DataFrame, yanit: str, grup: str):
    _sutun_dogrula(df, [yanit, grup])
    duzeyler = sorted(df[grup].dropna().unique(), key=str)
    if len(duzeyler) < 2:
        raise ValueError("Grup sütunu en az 2 düzey içermeli")
    g1 = df.loc[df[grup] == duzeyler[0], yanit].dropna()
    g2 = df.loc[df[grup] == duzeyler[1], yanit].dropna()
    return duzeyler[:2], g1, g2


def _cok_grup_bol(df: pd.DataFrame, yanit: str, grup: str):
    _sutun_dogrula(df, [yanit, grup])
    gruplar = [
        g[yanit].dropna().values
        for _, g in df.groupby(grup, observed=True)
        if len(g[yanit].dropna()) > 0
    ]
    if len(gruplar) < 2:
        raise ValueError("En az 2 geçerli grup gerekli")
    return gruplar


def _parse_recode_map(raw: str) -> dict:
    mapping = {}
    for parca in raw.split(","):
        parca = parca.strip()
        if not parca or "=" not in parca:
            continue
        k, v = [x.strip() for x in parca.split("=", 1)]
        try:
            k_val = float(k) if "." in k else int(k)
        except ValueError:
            k_val = k
        try:
            v_val = float(v) if "." in v else int(v)
        except ValueError:
            v_val = v
        mapping[k_val] = v_val
    if not mapping:
        raise ValueError("En az bir 'eski=yeni' eşlemesi girin (örn: A=1, B=2)")
    return mapping


# ---------------------------------------------------------------------------
# Veri Yönetimi Adaptörleri
# ---------------------------------------------------------------------------


def _veri_bilgisi(df, p):
    from agrista.data import AgristaData
    return AgristaData(df).info()


def _sirala(df, p):
    from agrista.data import sort_cases
    kol = _kolonlar(p, "kolonlar")
    if not kol:
        raise ValueError("Sıralama için en az bir sütun seçin")
    yeni = sort_cases(df, by=kol, ascending=p.get("yon", "artan") == "artan")
    return {"dataframe": yeni, "summary": {"islem": "Vakaları Sırala", "siralanan_sutunlar": kol, "satir": len(yeni)}}


def _eksik_sil(df, p):
    from agrista.data import AgristaData
    kol = _kolonlar(p, "kolonlar")
    once = len(df)
    yeni = AgristaData(df).drop_nulls(columns=kol or None).dataframe
    return {
        "dataframe": yeni,
        "summary": {
            "islem": "Eksik Satırları Temizle",
            "onceki_satir": once,
            "kalan_satir": len(yeni),
            "silinen_satir": once - len(yeni),
        },
    }


def _yinelenen(df, p):
    from agrista.data import identify_duplicates
    kol = _kolonlar(p, "kolonlar")
    return identify_duplicates(df, columns=kol or None)


def _toplu_ozet(df, p):
    from agrista.data import aggregate_data
    kirilim = _kolonlar(p, "kirilim")
    if not kirilim:
        raise ValueError("En az bir kırılım sütunu seçin")
    res = aggregate_data(df, break_cols=kirilim, agg_map={p["deger"]: p["islev"]})
    return {"ozet_tablo": res}


def _vaka_agirlik(df, p):
    from agrista.data import weight_cases
    return weight_cases(df, p["agirlik"])


def _dosya_bol(df, p):
    from agrista.data import split_file
    gruplar = split_file(df, p["grup"])
    return {
        "grup_sayisi": len(gruplar),
        "grup_boyutlari": {str(k): len(v) for k, v in gruplar.items()},
    }


# ---------------------------------------------------------------------------
# Dönüşüm (Transform) Adaptörleri
# ---------------------------------------------------------------------------


def _compute(df, p):
    from agrista.transform import compute
    if not p["yeni_sutun"] or not p["ifade"]:
        raise ValueError("Yeni sütun adı ve ifade boş olamaz")
    yeni = compute(df, p["yeni_sutun"], p["ifade"])
    return {
        "dataframe": yeni,
        "summary": {"islem": "Değişken Hesapla", "yeni_sutun": p["yeni_sutun"], "ifade": p["ifade"]},
    }


def _recode(df, p):
    from agrista.transform import recode
    mapping = _parse_recode_map(p["esleme"])
    hedef = p["yeni_sutun"] or f"{p['kolon']}_kodlu"
    yeni = recode(df, p["kolon"], mapping, new_column=hedef)
    return {
        "dataframe": yeni,
        "summary": {"islem": "Yeniden Kodla", "kaynak": p["kolon"], "hedef": hedef, "esleme": mapping},
    }


def _oto_recode(df, p):
    from agrista.transform import automatic_recode
    hedef = p["yeni_sutun"] or f"{p['kolon']}_kod"
    yeni = automatic_recode(df, p["kolon"], new_column=hedef)
    return {"dataframe": yeni, "summary": {"islem": "Otomatik Yeniden Kodla", "hedef": hedef}}


def _binning(df, p):
    from agrista.transform import bin_variable
    hedef = p["yeni_sutun"] or f"{p['kolon']}_grup"
    yeni = bin_variable(df, p["kolon"], bins=int(p["kutu"]), method=p["yontem"], new_column=hedef)
    return {
        "dataframe": yeni,
        "summary": {"islem": "Kategorile (Binning)", "hedef": hedef, "kutu_sayisi": int(p["kutu"])},
    }


def _rank_cases(df, p):
    from agrista.transform import rank_cases
    hedef = p["yeni_sutun"] or f"{p['kolon']}_sira"
    yeni = rank_cases(df, p["kolon"], new_column=hedef, ascending=p.get("yon", "artan") == "artan")
    return {"dataframe": yeni, "summary": {"islem": "Vakaları Sırala (Rank)", "hedef": hedef}}


def _impute(df, p):
    from agrista.transform import replace_missing
    kol = _kolonlar(p, "kolonlar")
    yeni, rapor = replace_missing(df, columns=kol or None, method=p["yontem"])
    return {"dataframe": yeni, "summary": {"islem": "Eksik Değer Tamamlama", "yontem": p["yontem"], "rapor": rapor}}


def _zaman_serisi_deg(df, p):
    from agrista.transform import create_time_series
    hedef = p["yeni_sutun"] or f"{p['kolon']}_{p['islev']}"
    yeni = create_time_series(
        df, p["kolon"], function=p["islev"], periods=int(p["donem"]), window=int(p["pencere"]), new_column=hedef
    )
    return {"dataframe": yeni, "summary": {"islem": "Zaman Serisi Değişkeni", "hedef": hedef, "islev": p["islev"]}}


# ---------------------------------------------------------------------------
# Betimsel & Ortalama Karşılaştırma & Parametrik Olmayan Adaptörler
# ---------------------------------------------------------------------------


def _betimsel(df, p):
    from agrista.analysis import descriptive_stats
    kol = _kolonlar(p, "kolonlar")
    if kol:
        _sutun_dogrula(df, kol)
        return descriptive_stats(df[kol])
    return descriptive_stats(df)


def _frekans(df, p):
    from agrista.analysis import frequencies
    kol = _kolonlar(p, "kolonlar")
    return frequencies(df, columns=kol or None)


def _capraz(df, p):
    from agrista.analysis import crosstabs
    return crosstabs(df, p["satir"], p["sutun"])


def _oran(df, p):
    from agrista.analysis import ratio_statistics
    grup = p.get("grup") or None
    return ratio_statistics(df, p["pay"], p["payda"], group_col=grup)


def _normallik(df, p):
    from agrista.analysis import normality_test
    return normality_test(df[p["kolon"]])


def _homojenlik(df, p):
    from agrista.analysis import homogeneity_test
    gruplar = _cok_grup_bol(df, p["yanit"], p["grup"])
    return homogeneity_test(*gruplar)


def _tek_orneklem_t(df, p):
    from agrista.analysis import one_sample_t_test
    return one_sample_t_test(df[p["kolon"]], test_value=float(p["deger"]))


def _bagimsiz_t(df, p):
    from agrista.analysis import t_test
    duzeyler, g1, g2 = _iki_grup_bol(df, p["yanit"], p["grup"])
    res = t_test(g1, g2)
    res["karsilastirilan_gruplar"] = [str(duzeyler[0]), str(duzeyler[1])]
    return res


def _eslestirilmis_t(df, p):
    from agrista.analysis import paired_t_test
    return paired_t_test(df[p["once"]], df[p["sonra"]])


def _anova_tukey(df, p):
    from agrista.analysis import anova_one_way, posthoc_tukey
    gruplar = _cok_grup_bol(df, p["yanit"], p["grup"])
    return {
        "anova": anova_one_way(*gruplar),
        "tukey": posthoc_tukey(df, p["yanit"], p["grup"]),
    }


def _duncan(df, p):
    from agrista.analysis import posthoc_duncan
    return posthoc_duncan(df, p["yanit"], p["grup"])


def _means_rapor(df, p):
    from agrista.analysis import means_report
    gruplar = _kolonlar(p, "gruplar")
    if not gruplar:
        raise ValueError("En az bir grup sütunu seçin")
    return means_report(df, p["yanit"], gruplar)


def _glm_univariate(df, p):
    from agrista.analysis import glm_univariate
    fakt = _kolonlar(p, "faktorler")
    kov = _kolonlar(p, "kovaryetler") or None
    if not fakt:
        raise ValueError("En az bir faktör sütunu seçin")
    return glm_univariate(
        df, response=p["yanit"], between_factors=fakt, covariates=kov, ss_type=int(p.get("ss_tipi", 3)), posthoc=None
    )


def _glm_tekrarli(df, p):
    from agrista.analysis import glm_repeated_measures
    kosullar = _kolonlar(p, "kosullar")
    if len(kosullar) < 2:
        raise ValueError("Tekrarlı ölçüm için en az 2 ölçüm sütunu seçin")
    return glm_repeated_measures(df, response_cols=kosullar, subject_col=p["denek"])


def _mann_whitney(df, p):
    from agrista.analysis import mann_whitney_u
    duzeyler, g1, g2 = _iki_grup_bol(df, p["yanit"], p["grup"])
    res = mann_whitney_u(g1, g2)
    res["karsilastirilan_gruplar"] = [str(duzeyler[0]), str(duzeyler[1])]
    return res


def _kruskal(df, p):
    from agrista.analysis import kruskal_wallis
    gruplar = _cok_grup_bol(df, p["yanit"], p["grup"])
    return kruskal_wallis(*gruplar)


def _wilcoxon(df, p):
    from agrista.analysis import wilcoxon_test
    return wilcoxon_test(df[p["once"]], df[p["sonra"]])


def _friedman(df, p):
    from agrista.analysis import friedman_test
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 3:
        raise ValueError("Friedman testi için en az 3 ölçüm sütunu seçin")
    _sutun_dogrula(df, kol)
    return friedman_test(df[kol].dropna())


def _ks_one_sample(df, p):
    from agrista.analysis import kolmogorov_smirnov_one_sample
    return kolmogorov_smirnov_one_sample(df[p["kolon"]])


def _runs_test(df, p):
    from agrista.analysis import runs_test
    s = df[p["kolon"]].dropna().astype(float)
    kesim = p.get("kesim", "median")
    cut = float(s.mean()) if kesim == "mean" else None
    return runs_test(s, cut_point=cut)


def _binomial_test(df, p):
    from agrista.analysis import binomial_test
    return binomial_test(df[p["kolon"]], test_proportion=float(p["oran"]))


# ---------------------------------------------------------------------------
# Korelasyon, Ölçek, Regresyon, Sınıflandırma, Boyut İndirgeme
# ---------------------------------------------------------------------------


def _korelasyon(df, p):
    from agrista.analysis import correlation_analysis
    kol = _kolonlar(p, "kolonlar")
    alt = df[kol] if kol else df
    return correlation_analysis(alt, method=p.get("yontem", "pearson"))


def _kismi_kor(df, p):
    from agrista.analysis import partial_correlation
    kontrol = _kolonlar(p, "kontrol")
    if not kontrol:
        raise ValueError("En az bir kontrol değişkeni seçin")
    return partial_correlation(df, p["x"], p["y"], kontrol, method=p.get("yontem", "pearson"))


def _mesafe_matrisi(df, p):
    from agrista.analysis import distance_matrix
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 2:
        raise ValueError("En az 2 sayısal değişken seçin")
    return distance_matrix(df, kol, measure=p.get("olcu", "euclidean"), between=p.get("aralik", "variables"))


def _cronbach(df, p):
    from agrista.sensory import cronbach_alpha
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 2:
        raise ValueError("Cronbach alfa için en az 2 madde sütunu seçin")
    _sutun_dogrula(df, kol)
    return cronbach_alpha(df[kol].dropna())


def _basit_reg(df, p):
    from agrista.analysis import linear_regression
    return linear_regression(df[p["x"]], df[p["y"]])


def _coklu_reg(df, p):
    from agrista.analysis import multiple_regression
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return multiple_regression(df, target=p["yanit"], predictors=acik)


def _wls_reg(df, p):
    from agrista.analysis import weight_estimation
    return weight_estimation(df[p["x"]], df[p["y"]])


def _multinom(df, p):
    from agrista.analysis import multinomial_logistic_regression
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return multinomial_logistic_regression(df, p["yanit"], acik)


def _ordlogit(df, p):
    from agrista.analysis import ordinal_logistic_regression
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return ordinal_logistic_regression(df, p["yanit"], acik)


def _gee(df, p):
    from agrista.analysis import gee_model
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return gee_model(
        df,
        response=p["yanit"],
        covariates=acik,
        group_col=p["grup"],
        family=p.get("aile", "gaussian"),
        cov_struct=p.get("yapi", "exchangeable"),
    )


def _glmm(df, p):
    from agrista.models import glmm
    sabit = _kolonlar(p, "sabitler")
    if not sabit:
        raise ValueError("En az bir sabit etki sütunu seçin")
    return glmm(df, response=p["yanit"], fixed_effects=sabit, groups_col=p["grup"], family=p.get("aile", "gaussian"))


def _faktor(df, p):
    from agrista.genetics import factor_analysis
    kol = _kolonlar(p, "kolonlar") or None
    return factor_analysis(df, columns=kol, n_factors=int(p["n_faktor"]), rotation=p.get("dondurme", "varimax"))


def _pca(df, p):
    from agrista.genetics import pca_analysis
    kol = _kolonlar(p, "kolonlar") or None
    n_comp = int(p["bilesen"]) if int(p["bilesen"]) > 0 else None
    return pca_analysis(df, columns=kol, n_components=n_comp)


def _uyusum(df, p):
    from agrista.analysis import correspondence_analysis
    return correspondence_analysis(df, p["satir"], p["sutun"], n_dims=int(p["boyut"]))


def _mds(df, p):
    from agrista.analysis import distance_matrix, multidimensional_scaling
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 3:
        raise ValueError("MDS için en az 3 sayısal sütun seçin")
    dm = distance_matrix(df, kol, between="variables")["distances"]
    return multidimensional_scaling(dm, n_dims=int(p["boyut"]))


def _discriminant(df, p):
    from agrista.analysis import discriminant_analysis
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return discriminant_analysis(df, p["grup"], acik)


def _knn(df, p):
    from agrista.analysis import nearest_neighbor_analysis
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return nearest_neighbor_analysis(df, p["grup"], acik, k=int(p["k"]))


def _twostep(df, p):
    from agrista.analysis import twostep_cluster
    kol = _kolonlar(p, "kolonlar")
    if not kol:
        raise ValueError("En az bir sayısal sütun seçin")
    return twostep_cluster(df, kol, max_clusters=int(p["maks_kume"]))


def _kmeans(df, p):
    from agrista.genetics import kmeans_cluster
    kol = _kolonlar(p, "kolonlar")
    if not kol:
        raise ValueError("En az bir sayısal sütun seçin")
    return kmeans_cluster(df, kol, n_clusters=int(p["k"]))


# ---------------------------------------------------------------------------
# Zaman Serisi, Yaşam Analizi, Kalite, ROC, Bootstrap, Rapor, Anket
# ---------------------------------------------------------------------------


def _ses(df, p):
    from agrista.forecasting import exponential_smoothing
    return exponential_smoothing(df[p["kolon"]].dropna(), alpha=float(p["alpha"]))


def _holt_winters(df, p):
    from agrista.forecasting import holt_winters
    return holt_winters(df[p["kolon"]].dropna(), period=int(p["periyot"]), horizon=int(p["ufuk"]))


def _ayristirma(df, p):
    from agrista.forecasting import seasonal_decomposition
    return seasonal_decomposition(df[p["kolon"]].dropna(), period=int(p["periyot"]), model=p.get("model", "additive"))


def _arima(df, p):
    from agrista.forecasting import arima_forecast
    return arima_forecast(
        df[p["kolon"]].dropna(),
        order=(int(p["p"]), int(p["d"]), int(p["q"])),
        horizon=int(p["ufuk"]),
    )


def _kaplan_meier(df, p):
    from agrista.survival import kaplan_meier
    return kaplan_meier(df[p["zaman"]], df[p["olay"]])


def _log_rank(df, p):
    from agrista.survival import log_rank_test
    _sutun_dogrula(df, [p["zaman"], p["olay"], p["grup"]])
    duzeyler = sorted(df[p["grup"]].dropna().unique(), key=str)
    if len(duzeyler) < 2:
        raise ValueError("Log-rank için en az 2 grup gerekli")
    g1 = df[df[p["grup"]] == duzeyler[0]]
    g2 = df[df[p["grup"]] == duzeyler[1]]
    return log_rank_test(g1[p["zaman"]], g1[p["olay"]], g2[p["zaman"]], g2[p["olay"]])


def _life_tables(df, p):
    from agrista.survival import life_tables
    return life_tables(df[p["zaman"]], df[p["olay"]], interval_width=float(p["aralik"]))


def _cox(df, p):
    from agrista.survival import cox_regression
    kov = _kolonlar(p, "degiskenler")
    if not kov:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    _sutun_dogrula(df, [p["zaman"], p["olay"]] + kov)
    alt = df[[p["zaman"], p["olay"]] + kov].dropna()
    return cox_regression(alt[p["zaman"]], alt[p["olay"]], alt[kov])


def _xbar_r(df, p):
    from agrista.quality import xbar_r_chart
    return xbar_r_chart(df[p["kolon"]].dropna(), subgroup_size=int(p["altgrup"]))


def _pareto(df, p):
    from agrista.quality import pareto_analysis
    return pareto_analysis(df[p["kolon"]].dropna())


def _cpk(df, p):
    from agrista.quality import process_capability
    return process_capability(df[p["kolon"]].dropna(), lsl=float(p["lsl"]), usl=float(p["usl"]))


def _roc(df, p):
    from agrista.analysis import roc_curve
    return roc_curve(df[p["gercek"]], df[p["skor"]])


def _bootstrap(df, p):
    from agrista.analysis import bootstrap_statistic
    stat_map = {"mean": np.mean, "median": np.median, "std": np.std}
    stat_name = p.get("istatistik", "mean")
    stat_fn = stat_map.get(stat_name, np.mean)
    return bootstrap_statistic(
        df[p["kolon"]].dropna(),
        statistic=stat_fn,
        n_bootstrap=int(p["tekrar"]),
        ci=float(p["guven"]),
        seed=42,
    )


def _loglinear(df, p):
    from agrista.analysis import loglinear_analysis
    return loglinear_analysis(df, p["satir"], p["sutun"])


def _custom_tables(df, p):
    from agrista.analysis import custom_tables
    satir = _kolonlar(p, "satirlar")
    if not satir:
        raise ValueError("En az bir satır gruplama sütunu seçin")
    sutun = _kolonlar(p, "sutunlar") or None
    return custom_tables(df, rows=satir, columns=sutun, values=p["deger"])


def _multresp(df, p):
    from agrista.analysis import multiple_response_frequencies
    kol = _kolonlar(p, "kolonlar")
    if not kol:
        raise ValueError("En az bir ikili yanıt sütunu seçin")
    return multiple_response_frequencies(df, kol, counted_value=int(p["deger"]))


def _case_summaries(df, p):
    from agrista.analysis import case_summaries
    kol = _kolonlar(p, "kolonlar") or None
    return case_summaries(df, columns=kol, n_cases=int(p["n"]))


def _rfm(df, p):
    from agrista.marketing import rfm_analysis
    return rfm_analysis(df, p["musteri"], p["tarih"], p["tutar"])


def _prospect(df, p):
    from agrista.marketing import prospect_profiles
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return prospect_profiles(df, p["yanit"], acik)


def _svy_mean(df, p):
    from agrista.survey import survey_design, svy_mean, svy_total
    tasarim = survey_design(
        df,
        weight_col=p.get("agirlik") or None,
        id_col=p.get("psu") or None,
        strata_col=p.get("tabaka") or None,
    )
    return {"ortalama": svy_mean(tasarim, p["degisken"]), "toplam": svy_total(tasarim, p["degisken"])}


def _svy_ratio(df, p):
    from agrista.survey import survey_design, svy_ratio
    tasarim = survey_design(
        df,
        weight_col=p.get("agirlik") or None,
        id_col=p.get("psu") or None,
        strata_col=p.get("tabaka") or None,
    )
    return svy_ratio(tasarim, p["pay"], p["payda"])


def _svy_logit(df, p):
    from agrista.survey import survey_design, survey_logistic
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    tasarim = survey_design(
        df,
        weight_col=p.get("agirlik") or None,
        id_col=p.get("psu") or None,
        strata_col=p.get("tabaka") or None,
    )
    return survey_logistic(tasarim, p["yanit"], acik)


# ---------------------------------------------------------------------------
# Tarım Alt Branş Modülleri Adaptörleri (8 Branş)
# ---------------------------------------------------------------------------


def _rcbd_anova(df, p):
    from agrista.experimental import FieldTrialAnalyzer
    return FieldTrialAnalyzer(df).rcbd_analysis(p["yanit"], p["uygulama"], p["blok"])


def _latin_square(df, p):
    from agrista.experimental import latin_square_anova
    return latin_square_anova(df, p["yanit"], p["satir"], p["sutun"], p["uygulama"])


def _factorial(df, p):
    from agrista.experimental import factorial_anova
    fakt = _kolonlar(p, "faktorler")
    if len(fakt) < 2:
        raise ValueError("Faktöriyel ANOVA için en az 2 faktör seçin")
    return factorial_anova(df, p["yanit"], fakt)


def _split_plot(df, p):
    from agrista.experimental import split_plot_anova
    return split_plot_anova(df, p["yanit"], p["blok"], p["ana_parsel"], p["alt_parsel"])


def _split_plot_gen(df, p):
    from agrista.experimental import ExperimentalDesign
    ana = [x.strip() for x in p["ana"].split(",") if x.strip()]
    alt = [x.strip() for x in p["alt"].split(",") if x.strip()]
    res = ExperimentalDesign.split_plot(ana, alt, n_blocks=int(p["blok"]))
    return {
        "dataframe": res["dataframe"],
        "summary": {k: v for k, v in res.items() if k != "dataframe"},
    }


def _sample_size(df, p):
    from agrista.experimental import ExperimentalDesign
    return ExperimentalDesign.sample_size_calculation(
        mean_diff=float(p["fark"]),
        std_dev=float(p["std"]),
        alpha=float(p["alpha"]),
        power=float(p["guc"]),
    )


def _audpc(df, p):
    from agrista.protection import audpc
    return audpc(df[p["zaman"]], df[p["siddet"]])


def _disease_fit(df, p):
    from agrista.protection import disease_progress_fit
    return disease_progress_fit(df[p["zaman"]], df[p["siddet"]], model_type=p.get("model", "logistic"))


def _probit_lc50(df, p):
    from agrista.protection import probit_dose_response
    return probit_dose_response(df[p["doz"]], df[p["olen"]], df[p["toplam"]], log_dose=bool(p.get("log_doz", True)))


def _loglogistic_gr50(df, p):
    from agrista.protection import loglogistic_dose_response
    return loglogistic_dose_response(df[p["doz"]], df[p["yanit"]])


def _abbott(df, p):
    from agrista.protection import abbott_efficiency
    return abbott_efficiency(float(p["kontrol"]), float(p["uygulama"]))


def _path_analysis(df, p):
    from agrista.genetics import path_analysis
    acik = _kolonlar(p, "degiskenler")
    if len(acik) < 2:
        raise ValueError("Yol analizi için en az 2 açıklayıcı değişken seçin")
    return path_analysis(df, p["hedef"], acik)


def _ammi(df, p):
    from agrista.genetics import ammi_analysis
    return ammi_analysis(df, p["genotip"], p["cevre"], p["yanit"], n_ipca=int(p["n_ipca"]))


def _gge(df, p):
    from agrista.genetics import gge_biplot
    return gge_biplot(df, p["genotip"], p["cevre"], p["yanit"])


def _stabilite(df, p):
    from agrista.genetics import stability_indices
    return stability_indices(df, p["genotip"], p["cevre"], p["yanit"])


def _cluster_gen(df, p):
    from agrista.genetics import cluster_genotypes
    kol = _kolonlar(p, "kolonlar")
    if not kol:
        raise ValueError("En az bir sayısal özellik seçin")
    return cluster_genotypes(df, kol, n_clusters=int(p["kume"]), method=p.get("yontem", "ward"))


def _mahalanobis(df, p):
    from agrista.genetics import mahalanobis_d2
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 2:
        raise ValueError("En az 2 sayısal özellik seçin")
    return mahalanobis_d2(df, kol, group_col=p.get("grup") or None)


def _hedonik(df, p):
    from agrista.sensory import hedonic_summary
    return hedonic_summary(df, p["ornek"], p["panelist"], p["puan"])


def _panel_anova(df, p):
    from agrista.sensory import panel_anova
    return panel_anova(df, p["puan"], p["ornek"], p["panelist"])


def _kendall_w(df, p):
    from agrista.sensory import kendall_w
    kol = _kolonlar(p, "kolonlar")
    if len(kol) < 2:
        raise ValueError("En az 2 panelist sütunu seçin")
    _sutun_dogrula(df, kol)
    return kendall_w(df[kol].dropna())


def _animal_lmm(df, p):
    from agrista.animal import mixed_model
    sabit = _kolonlar(p, "sabitler")
    if not sabit:
        raise ValueError("En az bir sabit etki sütunu seçin")
    return mixed_model(df, p["yanit"], sabit, groups_col=p["grup"])


def _wood_laktasyon(df, p):
    from agrista.animal import fit_wood
    return fit_wood(df[p["zaman"]], df[p["sut"]])


def _laktasyon_ozet(df, p):
    from agrista.animal import lactation_summary
    return lactation_summary(df[p["sut"]].dropna(), interval_days=float(p["aralik"]))


def _rsm_opt(df, p):
    from agrista.engineering import find_optimum, rsm_fit
    fakt = _kolonlar(p, "faktorler")
    if len(fakt) < 2:
        raise ValueError("RSM için en az 2 faktör sütunu seçin")
    fit = rsm_fit(df, p["yanit"], fakt)
    araliklar = {f: (float(df[f].min()), float(df[f].max())) for f in fakt}
    opt = find_optimum(fit, araliklar, maximize=p.get("hedef", "maksimum") == "maksimum")
    return {"rsm_model": fit, "optimum": opt}


def _taguchi(df, p):
    from agrista.engineering import taguchi_analyze
    fakt = _kolonlar(p, "faktorler")
    if not fakt:
        raise ValueError("En az bir faktör sütunu seçin")
    return taguchi_analyze(df, p["yanit"], fakt, goal=p.get("hedef", "larger"))


def _varyogram(df, p):
    from agrista.spatial import fit_variogram_model, spatial_summary
    ozet = spatial_summary(df[p["x"]], df[p["y"]], df[p["deger"]], n_lags=int(p["lag"]))
    v = ozet["variogram"]
    teorik = fit_variogram_model(v["lags"], v["semivariance"], model=p.get("model", "spherical"))
    ozet["teorik_model"] = teorik
    return ozet


def _kriging(df, p):
    from agrista.spatial import ordinary_kriging
    kx = df[p["x"]].to_numpy(dtype=float)
    ky = df[p["y"]].to_numpy(dtype=float)
    kv = df[p["deger"]].to_numpy(dtype=float)
    n_grid = max(3, int(p["izgara"]))
    gx = np.linspace(float(np.nanmin(kx)), float(np.nanmax(kx)), n_grid)
    gy = np.linspace(float(np.nanmin(ky)), float(np.nanmax(ky)), n_grid)
    res = ordinary_kriging(kx, ky, kv, gx, gy, model=p.get("model", "spherical"))
    return {
        "model": res["variogram_model"],
        "varyogram_parametreleri": res["variogram_params"],
        "izgara_boyutu": f"{n_grid} × {n_grid}",
        "ortalama_tahmin": res["mean_prediction"],
        "min_tahmin": float(np.min(res["predictions"])),
        "maks_tahmin": float(np.max(res["predictions"])),
        "ortalama_kriging_varyansi": res["mean_variance"],
        "bilinen_nokta_sayisi": res["n_known"],
    }


def _dea(df, p):
    from agrista.economics import dea_efficiency
    girdiler = _kolonlar(p, "girdiler")
    ciktilar = _kolonlar(p, "ciktilar")
    if not girdiler or not ciktilar:
        raise ValueError("En az bir girdi ve bir çıktı sütunu seçin")
    _sutun_dogrula(df, girdiler + ciktilar)
    alt = df[girdiler + ciktilar].dropna()
    return dea_efficiency(alt[girdiler], alt[ciktilar], model=p.get("model", "CCR"))


def _sfa(df, p):
    from agrista.economics import stochastic_frontier
    girdiler = _kolonlar(p, "girdiler")
    if not girdiler:
        raise ValueError("SFA için en az bir girdi sütunu seçin")
    return stochastic_frontier(df, p["cikti"], girdiler, log_transform=bool(p.get("log_donusum", True)))


def _benimseme_logit(df, p):
    from agrista.economics import adoption_logit
    acik = _kolonlar(p, "degiskenler")
    if not acik:
        raise ValueError("En az bir açıklayıcı değişken seçin")
    return adoption_logit(df, p["yanit"], acik, link=p.get("baglanti", "logit"))


def _kismi_butce(df, p):
    from agrista.economics import partial_budget
    return partial_budget(
        added_revenue=float(p["ek_gelir"]),
        reduced_costs=float(p["azalan_maliyet"]),
        added_costs=float(p["ek_maliyet"]),
        reduced_revenue=float(p["azalan_gelir"]),
    )


# ---------------------------------------------------------------------------
# Menü Sabitleri ve Bildirimsel Kayıt (REGISTRY)
# ---------------------------------------------------------------------------

M_VERI = "🗃️ Veri"
M_DONUSUM = "🔁 Dönüşüm"
M_ANALIZ = "📊 Analiz"
M_TARIM = "🌾 Tarım Branşları"

S_BETIMSEL = "Betimsel İstatistikler"
S_ORTALAMA = "Ortalama Karşılaştırma"
S_NONPARAM = "Parametrik Olmayan Testler"
S_KOR_OLCEK = "Korelasyon ve Ölçek"
S_REGRESYON = "Regresyon ve Karışık Modeller"
S_SINIF_BOYUT = "Sınıflandırma ve Boyut İndirgeme"
S_ZAMAN_YASAM = "Zaman Serisi ve Yaşam Analizi"
S_KALITE_RAPOR = "Kalite, ROC, Bootstrap ve Raporlar"
S_ANKET = "Karmaşık Örneklem (Complex Samples)"

T_DENEY = "Deneysel Tasarım & Tarla Denemeleri"
T_KORUMA = "Bitki Koruma"
T_TARLA = "Tarla Bitkileri ve Islah"
T_BAHCE = "Bahçe Bitkileri (Duyusal)"
T_ZOOTEKNI = "Zootekni"
T_MAKINE = "Tarım Makineleri (RSM & Taguchi)"
T_TOPRAK = "Toprak Bilimi (Jeoistatistik)"
T_EKONOMI = "Tarım Ekonomisi"

REGISTRY: list[AnalysisSpec] = [
    # --- Veri Yönetimi ---
    AnalysisSpec("veri_bilgisi", M_VERI, "Veri Dosyası Bilgisi", _veri_bilgisi, []),
    AnalysisSpec(
        "sirala", M_VERI, "Vakaları Sırala (Sort Cases)", _sirala,
        [Param("kolonlar", "Sıralama sütunları", "columns"),
         Param("yon", "Yön", "choice", default="artan", choices=("artan", "azalan"))],
        mutates_df=True,
    ),
    AnalysisSpec(
        "eksik_sil", M_VERI, "Eksik Satırları Temizle (Drop Nulls)", _eksik_sil,
        [Param("kolonlar", "Sütunlar (boş = tümü)", "columns", required=False)],
        mutates_df=True,
    ),
    AnalysisSpec(
        "yinelenen", M_VERI, "Yinelenen Vakaları Belirle", _yinelenen,
        [Param("kolonlar", "Anahtar sütunlar (boş = tümü)", "columns", required=False)],
    ),
    AnalysisSpec(
        "toplu_ozet", M_VERI, "Toplu Özet (Aggregate)", _toplu_ozet,
        [Param("kirilim", "Kırılım (grup) sütunları", "columns"),
         Param("deger", "Özetlenecek sayısal sütun", "column"),
         Param("islev", "İstatistik", "choice", default="mean", choices=("mean", "sum", "median", "std", "min", "max", "count"))],
    ),
    AnalysisSpec(
        "vaka_agirlik", M_VERI, "Vaka Ağırlıklandırma (Weight Cases)", _vaka_agirlik,
        [Param("agirlik", "Ağırlık sütunu", "column")],
    ),
    AnalysisSpec(
        "dosya_bol", M_VERI, "Dosyayı Böl (Split File)", _dosya_bol,
        [Param("grup", "Grup sütunu", "column")],
    ),
    # --- Dönüşüm (Transform) ---
    AnalysisSpec(
        "compute", M_DONUSUM, "Değişken Hesapla (Compute)", _compute,
        [Param("yeni_sutun", "Yeni sütun adı", "text", default="yeni_degisken"),
         Param("ifade", "İfade (örn: verim_ton_ha * alan_ha)", "text")],
        mutates_df=True,
    ),
    AnalysisSpec(
        "recode", M_DONUSUM, "Yeniden Kodla (Recode)", _recode,
        [Param("kolon", "Kaynak sütun", "column"),
         Param("esleme", "Eşleme (örn: A=1, B=2)", "text"),
         Param("yeni_sutun", "Yeni sütun adı (boş = otomatik)", "text", required=False)],
        mutates_df=True,
    ),
    AnalysisSpec(
        "oto_recode", M_DONUSUM, "Otomatik Yeniden Kodla", _oto_recode,
        [Param("kolon", "Kategorik sütun", "column"),
         Param("yeni_sutun", "Yeni sütun adı (boş = otomatik)", "text", required=False)],
        mutates_df=True,
    ),
    AnalysisSpec(
        "binning", M_DONUSUM, "Kategorile (Binning)", _binning,
        [Param("kolon", "Sayısal sütun", "column"),
         Param("kutu", "Sınıf sayısı", "int", default=4),
         Param("yontem", "Yöntem", "choice", default="equal_width", choices=("equal_width", "equal_freq")),
         Param("yeni_sutun", "Yeni sütun adı (boş = otomatik)", "text", required=False)],
        mutates_df=True,
    ),
    AnalysisSpec(
        "rank_cases", M_DONUSUM, "Vakaları Sırala (Rank Cases)", _rank_cases,
        [Param("kolon", "Sayısal sütun", "column"),
         Param("yon", "Yön", "choice", default="artan", choices=("artan", "azalan")),
         Param("yeni_sutun", "Yeni sütun adı (boş = otomatik)", "text", required=False)],
        mutates_df=True,
    ),
    AnalysisSpec(
        "impute", M_DONUSUM, "Eksik Değerleri Tamamla (Impute)", _impute,
        [Param("kolonlar", "Sütunlar (boş = tüm sayısal)", "columns", required=False),
         Param("yontem", "Yöntem", "choice", default="mean", choices=("mean", "median", "ffill", "interpolate"))],
        mutates_df=True,
    ),
    AnalysisSpec(
        "zaman_serisi_deg", M_DONUSUM, "Zaman Serisi Değişkeni Oluştur", _zaman_serisi_deg,
        [Param("kolon", "Sayısal sütun", "column"),
         Param("islev", "Dönüşüm", "choice", default="lag",
               choices=("lag", "difference", "seasonal_difference", "moving_average")),
         Param("donem", "Dönem / gecikme", "int", default=1),
         Param("pencere", "Hareketli pencere", "int", default=3),
         Param("yeni_sutun", "Yeni sütun adı (boş = otomatik)", "text", required=False)],
        mutates_df=True,
    ),
    # --- Analiz: Betimsel ---
    AnalysisSpec(
        "betimsel", M_ANALIZ, "Betimsel özet tablosu", _betimsel,
        [Param("kolonlar", "Sütunlar (boş = tüm sayısal)", "columns", required=False)],
        submenu=S_BETIMSEL,
    ),
    AnalysisSpec(
        "frekans", M_ANALIZ, "Frekans tabloları", _frekans,
        [Param("kolonlar", "Sütunlar (boş = tüm kategorik)", "columns", required=False)],
        submenu=S_BETIMSEL,
    ),
    AnalysisSpec(
        "capraz", M_ANALIZ, "Çapraz tablolar (ki-kare)", _capraz,
        [Param("satir", "Satır değişkeni", "column"), Param("sutun", "Sütun değişkeni", "column")],
        submenu=S_BETIMSEL,
    ),
    AnalysisSpec(
        "oran", M_ANALIZ, "Oran istatistikleri", _oran,
        [Param("pay", "Pay değişkeni", "column"),
         Param("payda", "Payda değişkeni", "column"),
         Param("grup", "Grup sütunu (isteğe bağlı)", "column", required=False)],
        submenu=S_BETIMSEL,
    ),
    AnalysisSpec(
        "normallik", M_ANALIZ, "Normallik testi (Shapiro-Wilk)", _normallik,
        [Param("kolon", "Sayısal sütun", "column")],
        submenu=S_BETIMSEL,
    ),
    AnalysisSpec(
        "homojenlik", M_ANALIZ, "Varyans homojenliği (Levene)", _homojenlik,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_BETIMSEL,
    ),
    # --- Analiz: Ortalama Karşılaştırma ---
    AnalysisSpec(
        "tek_orneklem_t", M_ANALIZ, "Tek örneklem t-testi", _tek_orneklem_t,
        [Param("kolon", "Sayısal sütun", "column"), Param("deger", "Karşılaştırılacak değer", "numeric", default=0.0)],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "bagimsiz_t", M_ANALIZ, "Bağımsız iki örneklem t-testi", _bagimsiz_t,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "eslestirilmis_t", M_ANALIZ, "Eşleştirilmiş iki örneklem t-testi", _eslestirilmis_t,
        [Param("once", "Önce ölçümü", "column"), Param("sonra", "Sonra ölçümü", "column")],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "anova_tukey", M_ANALIZ, "Tek yönlü ANOVA + Tukey HSD", _anova_tukey,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "duncan", M_ANALIZ, "Duncan çoklu karşılaştırma testi", _duncan,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "means_rapor", M_ANALIZ, "Ortalama raporu (Means)", _means_rapor,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("gruplar", "Grup sütunları", "columns")],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "glm_univariate", M_ANALIZ, "Genel Doğrusal Model (Tek Değişkenli)", _glm_univariate,
        [Param("yanit", "Bağımlı değişken", "column"),
         Param("faktorler", "Faktörler", "columns"),
         Param("kovaryetler", "Kovaryetler (isteğe bağlı)", "columns", required=False),
         Param("ss_tipi", "Kareler toplamı tipi", "choice", default="3", choices=("1", "2", "3"))],
        submenu=S_ORTALAMA,
    ),
    AnalysisSpec(
        "glm_tekrarli", M_ANALIZ, "Tekrarlı Ölçümler (GLM)", _glm_tekrarli,
        [Param("kosullar", "Ölçüm sütunları", "columns"), Param("denek", "Denek sütunu", "column")],
        submenu=S_ORTALAMA,
    ),
    # --- Analiz: Parametrik Olmayan ---
    AnalysisSpec(
        "mann_whitney", M_ANALIZ, "Mann-Whitney U testi", _mann_whitney,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "kruskal_wallis", M_ANALIZ, "Kruskal-Wallis testi", _kruskal,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("grup", "Grup sütunu", "column")],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "wilcoxon", M_ANALIZ, "Wilcoxon işaretli sıra testi", _wilcoxon,
        [Param("once", "Önce ölçümü", "column"), Param("sonra", "Sonra ölçümü", "column")],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "friedman", M_ANALIZ, "Friedman testi", _friedman,
        [Param("kolonlar", "Tekrarlı ölçüm sütunları (≥3)", "columns")],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "ks_one", M_ANALIZ, "Tek örneklem Kolmogorov-Smirnov", _ks_one_sample,
        [Param("kolon", "Sayısal sütun", "column")],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "runs_test", M_ANALIZ, "Koşu (Runs) rastgelelik testi", _runs_test,
        [Param("kolon", "Sayısal sütun", "column"),
         Param("kesim", "Kesim noktası", "choice", default="median", choices=("median", "mean"))],
        submenu=S_NONPARAM,
    ),
    AnalysisSpec(
        "binomial_test", M_ANALIZ, "Binom testi", _binomial_test,
        [Param("kolon", "İkili (0/1) sütun", "column"), Param("oran", "Test oranı", "numeric", default=0.5)],
        submenu=S_NONPARAM,
    ),
    # --- Analiz: Korelasyon & Ölçek ---
    AnalysisSpec(
        "korelasyon", M_ANALIZ, "İki değişkenli korelasyon (Pearson/Spearman)", _korelasyon,
        [Param("kolonlar", "Sütunlar (boş = tüm sayısal)", "columns", required=False),
         Param("yontem", "Yöntem", "choice", default="pearson", choices=("pearson", "spearman"))],
        submenu=S_KOR_OLCEK,
    ),
    AnalysisSpec(
        "kismi_kor", M_ANALIZ, "Kısmi korelasyon", _kismi_kor,
        [Param("x", "Değişken 1", "column"),
         Param("y", "Değişken 2", "column"),
         Param("kontrol", "Kontrol değişkenleri", "columns"),
         Param("yontem", "Yöntem", "choice", default="pearson", choices=("pearson", "spearman"))],
        submenu=S_KOR_OLCEK,
    ),
    AnalysisSpec(
        "mesafe", M_ANALIZ, "Mesafe matrisi", _mesafe_matrisi,
        [Param("kolonlar", "Değişkenler", "columns"),
         Param("olcu", "Ölçü", "choice", default="euclidean", choices=("euclidean", "manhattan", "cosine", "correlation")),
         Param("aralik", "Düzey", "choice", default="variables", choices=("variables", "cases"))],
        submenu=S_KOR_OLCEK,
    ),
    AnalysisSpec(
        "cronbach", M_ANALIZ, "Güvenirlik analizi (Cronbach alfa)", _cronbach,
        [Param("kolonlar", "Ölçek maddeleri (≥2)", "columns")],
        submenu=S_KOR_OLCEK,
    ),
    # --- Analiz: Regresyon ve Karışık Modeller ---
    AnalysisSpec(
        "basit_reg", M_ANALIZ, "Basit doğrusal regresyon", _basit_reg,
        [Param("x", "Bağımsız değişken (X)", "column"), Param("y", "Bağımlı değişken (Y)", "column")],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "coklu_reg", M_ANALIZ, "Çoklu doğrusal regresyon (OLS)", _coklu_reg,
        [Param("yanit", "Bağımlı değişken", "column"), Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "wls_reg", M_ANALIZ, "Ağırlık tahmini regresyonu (WLS)", _wls_reg,
        [Param("x", "Bağımsız değişken (X)", "column"), Param("y", "Bağımlı değişken (Y)", "column")],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "multinom", M_ANALIZ, "Multinomial lojistik regresyon", _multinom,
        [Param("yanit", "Kategorik bağımlı değişken", "column"), Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "ordlogit", M_ANALIZ, "Ordinal lojistik regresyon (PLUM)", _ordlogit,
        [Param("yanit", "Sıralı bağımlı değişken", "column"), Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "gee", M_ANALIZ, "GEE (Genelleştirilmiş Tahmin Denklemleri)", _gee,
        [Param("yanit", "Bağımlı değişken", "column"),
         Param("degiskenler", "Açıklayıcılar", "columns"),
         Param("grup", "Küme/grup sütunu", "column"),
         Param("aile", "Aile", "choice", default="gaussian", choices=("gaussian", "binomial", "poisson", "gamma")),
         Param("yapi", "Korelasyon yapısı", "choice", default="exchangeable", choices=("independent", "exchangeable", "autoregressive"))],
        submenu=S_REGRESYON,
    ),
    AnalysisSpec(
        "glmm", M_ANALIZ, "GLMM (Genelleştirilmiş Karışık Model)", _glmm,
        [Param("yanit", "Bağımlı değişken", "column"),
         Param("sabitler", "Sabit etkiler", "columns"),
         Param("grup", "Rastgele grup sütunu", "column"),
         Param("aile", "Aile", "choice", default="gaussian", choices=("gaussian", "binomial", "poisson"))],
        submenu=S_REGRESYON,
    ),
    # --- Analiz: Sınıflandırma & Boyut İndirgeme ---
    AnalysisSpec(
        "faktor", M_ANALIZ, "Faktör analizi (Varimax)", _faktor,
        [Param("kolonlar", "Sütunlar (boş = tüm sayısal)", "columns", required=False),
         Param("n_faktor", "Faktör sayısı", "int", default=2),
         Param("dondurme", "Döndürme", "choice", default="varimax", choices=("varimax", "none"))],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "pca", M_ANALIZ, "Temel bileşenler analizi (PCA)", _pca,
        [Param("kolonlar", "Sütunlar (boş = tüm sayısal)", "columns", required=False),
         Param("bilesen", "Bileşen sayısı (0 = otomatik)", "int", default=0)],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "uyusum", M_ANALIZ, "Uyuşum analizi (Correspondence)", _uyusum,
        [Param("satir", "Satır değişkeni", "column"),
         Param("sutun", "Sütun değişkeni", "column"),
         Param("boyut", "Boyut sayısı", "int", default=2)],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "mds", M_ANALIZ, "Çok boyutlu ölçekleme (MDS)", _mds,
        [Param("kolonlar", "Değişkenler (≥3)", "columns"), Param("boyut", "Boyut sayısı", "int", default=2)],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "discriminant", M_ANALIZ, "Ayrımsama analizi (Discriminant)", _discriminant,
        [Param("grup", "Grup sütunu", "column"), Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "knn", M_ANALIZ, "En yakın komşu (k-NN)", _knn,
        [Param("grup", "Sınıf sütunu", "column"),
         Param("degiskenler", "Özellik sütunları", "columns"),
         Param("k", "Komşu sayısı (k)", "int", default=5)],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "twostep", M_ANALIZ, "İki aşamalı kümeleme (TwoStep)", _twostep,
        [Param("kolonlar", "Özellik sütunları", "columns"), Param("maks_kume", "Maksimum küme", "int", default=6)],
        submenu=S_SINIF_BOYUT,
    ),
    AnalysisSpec(
        "kmeans", M_ANALIZ, "K-Ortalamalar kümeleme (K-Means)", _kmeans,
        [Param("kolonlar", "Özellik sütunları", "columns"), Param("k", "Küme sayısı", "int", default=3)],
        submenu=S_SINIF_BOYUT,
    ),
    # --- Analiz: Zaman Serisi & Yaşam ---
    AnalysisSpec(
        "ses", M_ANALIZ, "Üstel düzleştirme (SES)", _ses,
        [Param("kolon", "Zaman serisi sütunu", "column"), Param("alpha", "Düzleştirme (alpha)", "numeric", default=0.3)],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "holt_winters", M_ANALIZ, "Holt-Winters mevsimsel kestirim", _holt_winters,
        [Param("kolon", "Zaman serisi sütunu", "column"),
         Param("periyot", "Mevsim periyodu", "int", default=4),
         Param("ufuk", "Kestirim ufku", "int", default=4)],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "ayristirma", M_ANALIZ, "Mevsimsel ayrıştırma", _ayristirma,
        [Param("kolon", "Zaman serisi sütunu", "column"),
         Param("periyot", "Mevsim periyodu", "int", default=4),
         Param("model", "Model", "choice", default="additive", choices=("additive", "multiplicative"))],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "arima", M_ANALIZ, "ARIMA kestirimi", _arima,
        [Param("kolon", "Zaman serisi sütunu", "column"),
         Param("p", "p (AR)", "int", default=1),
         Param("d", "d (Fark)", "int", default=1),
         Param("q", "q (MA)", "int", default=1),
         Param("ufuk", "Kestirim ufku", "int", default=5)],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "kaplan_meier", M_ANALIZ, "Kaplan-Meier sağkalım tablosu", _kaplan_meier,
        [Param("zaman", "Zaman sütunu", "column"), Param("olay", "Olay sütunu (0/1)", "column")],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "log_rank", M_ANALIZ, "Log-rank testi (iki grup)", _log_rank,
        [Param("zaman", "Zaman sütunu", "column"),
         Param("olay", "Olay sütunu (0/1)", "column"),
         Param("grup", "Grup sütunu", "column")],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "life_tables", M_ANALIZ, "Yaşam tabloları (aktüeryal)", _life_tables,
        [Param("zaman", "Zaman sütunu", "column"),
         Param("olay", "Olay sütunu (0/1)", "column"),
         Param("aralik", "Aralık genişliği", "numeric", default=1.0)],
        submenu=S_ZAMAN_YASAM,
    ),
    AnalysisSpec(
        "cox", M_ANALIZ, "Cox orantılı tehlike regresyonu", _cox,
        [Param("zaman", "Zaman sütunu", "column"),
         Param("olay", "Olay sütunu (0/1)", "column"),
         Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_ZAMAN_YASAM,
    ),
    # --- Analiz: Kalite, ROC, Bootstrap, Raporlar ---
    AnalysisSpec(
        "xbar_r", M_ANALIZ, "X̄-R kontrol grafiği istatistikleri", _xbar_r,
        [Param("kolon", "Ölçüm sütunu", "column"), Param("altgrup", "Alt grup boyutu", "int", default=5)],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "pareto", M_ANALIZ, "Pareto analizi", _pareto,
        [Param("kolon", "Hata/kategori sütunu", "column")],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "cpk", M_ANALIZ, "Süreç yeterliliği (Cp / Cpk)", _cpk,
        [Param("kolon", "Ölçüm sütunu", "column"),
         Param("lsl", "Alt spesifikasyon sınırı (LSL)", "numeric", default=0.0),
         Param("usl", "Üst spesifikasyon sınırı (USL)", "numeric", default=10.0)],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "roc", M_ANALIZ, "ROC / AUC (Youden eşik)", _roc,
        [Param("gercek", "Gerçek sınıf (0/1)", "column"), Param("skor", "Skor sütunu", "column")],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "bootstrap", M_ANALIZ, "Bootstrap güven aralığı", _bootstrap,
        [Param("kolon", "Sayısal sütun", "column"),
         Param("istatistik", "İstatistik", "choice", default="mean", choices=("mean", "median", "std")),
         Param("tekrar", "Tekrar sayısı", "int", default=1000),
         Param("guven", "Güven düzeyi", "numeric", default=0.95)],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "loglinear", M_ANALIZ, "Loglinear bağımsızlık modeli", _loglinear,
        [Param("satir", "Satır değişkeni", "column"), Param("sutun", "Sütun değişkeni", "column")],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "custom_tables", M_ANALIZ, "Özel tablolar (Custom Tables)", _custom_tables,
        [Param("satirlar", "Satır grupları", "columns"),
         Param("sutunlar", "Sütun grupları (isteğe bağlı)", "columns", required=False),
         Param("deger", "Değer sütunu", "column")],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "multresp", M_ANALIZ, "Çoklu yanıt frekansları", _multresp,
        [Param("kolonlar", "İkili yanıt sütunları", "columns"), Param("deger", "Sayılan değer", "int", default=1)],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "case_summaries", M_ANALIZ, "Vaka özetleri (Case Summaries)", _case_summaries,
        [Param("kolonlar", "Sütunlar (boş = tümü)", "columns", required=False), Param("n", "Gösterilecek vaka", "int", default=20)],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "rfm", M_ANALIZ, "RFM segmentasyonu", _rfm,
        [Param("musteri", "Müşteri/işletme sütunu", "column"),
         Param("tarih", "Tarih sütunu", "column"),
         Param("tutar", "Tutar sütunu", "column")],
        submenu=S_KALITE_RAPOR,
    ),
    AnalysisSpec(
        "prospect", M_ANALIZ, "Aday profilleri (Prospect Profiles)", _prospect,
        [Param("yanit", "Yanıt sütunu", "column"), Param("degiskenler", "Açıklayıcılar", "columns")],
        submenu=S_KALITE_RAPOR,
    ),
    # --- Analiz: Karmaşık Örneklem ---
    AnalysisSpec(
        "svy_mean", M_ANALIZ, "Anket ortalaması ve toplamı (Taylor)", _svy_mean,
        [Param("degisken", "Hedef değişken", "column"),
         Param("agirlik", "Ağırlık sütunu (isteğe bağlı)", "column", required=False),
         Param("psu", "PSU küme sütunu (isteğe bağlı)", "column", required=False),
         Param("tabaka", "Tabaka sütunu (isteğe bağlı)", "column", required=False)],
        submenu=S_ANKET,
    ),
    AnalysisSpec(
        "svy_ratio", M_ANALIZ, "Anket oranı (Taylor)", _svy_ratio,
        [Param("pay", "Pay değişkeni", "column"),
         Param("payda", "Payda değişkeni", "column"),
         Param("agirlik", "Ağırlık sütunu (isteğe bağlı)", "column", required=False),
         Param("psu", "PSU küme sütunu (isteğe bağlı)", "column", required=False),
         Param("tabaka", "Tabaka sütunu (isteğe bağlı)", "column", required=False)],
        submenu=S_ANKET,
    ),
    AnalysisSpec(
        "svy_logit", M_ANALIZ, "Anket lojistik regresyonu", _svy_logit,
        [Param("yanit", "İkili yanıt (0/1)", "column"),
         Param("degiskenler", "Açıklayıcılar", "columns"),
         Param("agirlik", "Ağırlık sütunu (isteğe bağlı)", "column", required=False),
         Param("psu", "PSU küme sütunu (isteğe bağlı)", "column", required=False),
         Param("tabaka", "Tabaka sütunu (isteğe bağlı)", "column", required=False)],
        submenu=S_ANKET,
    ),
    # --- Tarım Branşları: Deneysel Tasarım ---
    AnalysisSpec(
        "rcbd_anova", M_TARIM, "RCBD Varyans Analizi", _rcbd_anova,
        [Param("yanit", "Yanıt değişkeni", "column"),
         Param("uygulama", "Uygulama sütunu", "column"),
         Param("blok", "Blok sütunu", "column")],
        submenu=T_DENEY,
    ),
    AnalysisSpec(
        "latin_square", M_TARIM, "Latin Kare ANOVA", _latin_square,
        [Param("yanit", "Yanıt değişkeni", "column"),
         Param("satir", "Satır blok sütunu", "column"),
         Param("sutun", "Sütun blok sütunu", "column"),
         Param("uygulama", "Uygulama sütunu", "column")],
        submenu=T_DENEY,
    ),
    AnalysisSpec(
        "factorial", M_TARIM, "Faktöriyel ANOVA", _factorial,
        [Param("yanit", "Yanıt değişkeni", "column"), Param("faktorler", "Faktörler (≥2)", "columns")],
        submenu=T_DENEY,
    ),
    AnalysisSpec(
        "split_plot", M_TARIM, "Bölünmüş Parseller (Split-Plot ANOVA)", _split_plot,
        [Param("yanit", "Yanıt değişkeni", "column"),
         Param("blok", "Blok sütunu", "column"),
         Param("ana_parsel", "Ana parsel faktörü", "column"),
         Param("alt_parsel", "Alt parsel faktörü", "column")],
        submenu=T_DENEY,
    ),
    AnalysisSpec(
        "split_plot_gen", M_TARIM, "Bölünmüş Parsel Tasarımı Üret (Tabloya)", _split_plot_gen,
        [Param("ana", "Ana parsel düzeyleri (virgülle)", "text", default="Kuru,Normal,Yogun"),
         Param("alt", "Alt parsel düzeyleri (virgülle)", "text", default="C1,C2,C3"),
         Param("blok", "Blok sayısı", "int", default=4)],
        submenu=T_DENEY,
        mutates_df=True,
        requires_data=False,
    ),
    AnalysisSpec(
        "sample_size", M_TARIM, "Örneklem Boyutu Hesabı (Güç Analizi)", _sample_size,
        [Param("fark", "Hedef ortalama farkı (Δ)", "numeric", default=1.0),
         Param("std", "Standart sapma (σ)", "numeric", default=2.0),
         Param("alpha", "Anlamlılık (α)", "numeric", default=0.05),
         Param("guc", "İstatistiksel güç (1-β)", "numeric", default=0.80)],
        submenu=T_DENEY,
        requires_data=False,
    ),
    # --- Tarım Branşları: Bitki Koruma ---
    AnalysisSpec(
        "audpc", M_TARIM, "AUDPC (Hastalık İlerleme Alanı)", _audpc,
        [Param("zaman", "Zaman sütunu", "column"), Param("siddet", "Hastalık şiddeti sütunu", "column")],
        submenu=T_KORUMA,
    ),
    AnalysisSpec(
        "disease_fit", M_TARIM, "Hastalık İlerleme Eğrisi Uydurma", _disease_fit,
        [Param("zaman", "Zaman sütunu", "column"),
         Param("siddet", "Hastalık şiddeti sütunu", "column"),
         Param("model", "Model", "choice", default="logistic", choices=("logistic", "monomolecular"))],
        submenu=T_KORUMA,
    ),
    AnalysisSpec(
        "probit_lc50", M_TARIM, "Probit Doz-Yanıt (LC50 / LD50)", _probit_lc50,
        [Param("doz", "Doz sütunu", "column"),
         Param("olen", "Ölen birey sütunu", "column"),
         Param("toplam", "Toplam birey sütunu", "column"),
         Param("log_doz", "Log10 doz dönüşümü", "bool", default=True)],
        submenu=T_KORUMA,
    ),
    AnalysisSpec(
        "loglogistic_gr50", M_TARIM, "Log-Logistik Doz-Yanıt (GR50)", _loglogistic_gr50,
        [Param("doz", "Doz sütunu", "column"), Param("yanit", "Yanıt / canlı kalım sütunu", "column")],
        submenu=T_KORUMA,
    ),
    AnalysisSpec(
        "abbott", M_TARIM, "Abbott Etkinlik Düzeltmesi", _abbott,
        [Param("kontrol", "Kontrol canlı oranı / sayısı", "numeric", default=90.0),
         Param("uygulama", "Uygulama canlı oranı / sayısı", "numeric", default=18.0)],
        submenu=T_KORUMA,
        requires_data=False,
    ),
    # --- Tarım Branşları: Tarla Bitkileri ve Islah ---
    AnalysisSpec(
        "path_analysis", M_TARIM, "Yol (Path) Analizi", _path_analysis,
        [Param("hedef", "Hedef özellik (örn: verim)", "column"), Param("degiskenler", "Açıklayıcı özellikler (≥2)", "columns")],
        submenu=T_TARLA,
    ),
    AnalysisSpec(
        "ammi", M_TARIM, "AMMI G×E Etkileşim Analizi", _ammi,
        [Param("genotip", "Genotip sütunu", "column"),
         Param("cevre", "Çevre/lokasyon sütunu", "column"),
         Param("yanit", "Özellik (verim) sütunu", "column"),
         Param("n_ipca", "IPCA eksen sayısı", "int", default=2)],
        submenu=T_TARLA,
    ),
    AnalysisSpec(
        "gge", M_TARIM, "GGE Biplot Analizi", _gge,
        [Param("genotip", "Genotip sütunu", "column"),
         Param("cevre", "Çevre/lokasyon sütunu", "column"),
         Param("yanit", "Özellik (verim) sütunu", "column")],
        submenu=T_TARLA,
    ),
    AnalysisSpec(
        "stabilite", M_TARIM, "Stabilite İndeksleri (Finlay-Wilkinson)", _stabilite,
        [Param("genotip", "Genotip sütunu", "column"),
         Param("cevre", "Çevre/lokasyon sütunu", "column"),
         Param("yanit", "Özellik (verim) sütunu", "column")],
        submenu=T_TARLA,
    ),
    AnalysisSpec(
        "cluster_gen", M_TARIM, "Genotip Kümeleme (Hiyerarşik)", _cluster_gen,
        [Param("kolonlar", "Özellik sütunları", "columns"),
         Param("kume", "Küme sayısı", "int", default=3),
         Param("yontem", "Bağlantı", "choice", default="ward", choices=("ward", "average", "complete", "single"))],
        submenu=T_TARLA,
    ),
    AnalysisSpec(
        "mahalanobis", M_TARIM, "Mahalanobis D² Genetik Uzaklık", _mahalanobis,
        [Param("kolonlar", "Özellik sütunları (≥2)", "columns"),
         Param("grup", "Grup sütunu (isteğe bağlı)", "column", required=False)],
        submenu=T_TARLA,
    ),
    # --- Tarım Branşları: Bahçe Bitkileri (Duyusal) ---
    AnalysisSpec(
        "hedonik", M_TARIM, "Hedonik Özet + Friedman", _hedonik,
        [Param("ornek", "Örnek sütunu", "column"),
         Param("panelist", "Panelist sütunu", "column"),
         Param("puan", "Puan sütunu", "column")],
        submenu=T_BAHCE,
    ),
    AnalysisSpec(
        "panel_anova", M_TARIM, "Panelist × Örnek ANOVA", _panel_anova,
        [Param("puan", "Puan sütunu", "column"),
         Param("ornek", "Örnek sütunu", "column"),
         Param("panelist", "Panelist sütunu", "column")],
        submenu=T_BAHCE,
    ),
    AnalysisSpec(
        "kendall_w", M_TARIM, "Kendall W Uyum Katsayısı", _kendall_w,
        [Param("kolonlar", "Panelist sütunları (≥2)", "columns")],
        submenu=T_BAHCE,
    ),
    # --- Tarım Branşları: Zootekni ---
    AnalysisSpec(
        "animal_lmm", M_TARIM, "Karışık Doğrusal Model (LMM)", _animal_lmm,
        [Param("yanit", "Yanıt değişkeni", "column"),
         Param("sabitler", "Sabit etkiler", "columns"),
         Param("grup", "Hayvan / blok sütunu", "column")],
        submenu=T_ZOOTEKNI,
    ),
    AnalysisSpec(
        "wood_laktasyon", M_TARIM, "Wood Laktasyon Eğrisi", _wood_laktasyon,
        [Param("zaman", "Gün/hafta sütunu", "column"), Param("sut", "Süt verimi sütunu", "column")],
        submenu=T_ZOOTEKNI,
    ),
    AnalysisSpec(
        "laktasyon_ozet", M_TARIM, "Laktasyon Özeti", _laktasyon_ozet,
        [Param("sut", "Süt verimi sütunu", "column"), Param("aralik", "Kontrol aralığı (gün)", "numeric", default=30.0)],
        submenu=T_ZOOTEKNI,
    ),
    # --- Tarım Branşları: Tarım Makineleri ---
    AnalysisSpec(
        "rsm_opt", M_TARIM, "RSM Kuadratik Model + Optimum", _rsm_opt,
        [Param("yanit", "Yanıt sütunu", "column"),
         Param("faktorler", "Faktör sütunları (≥2)", "columns"),
         Param("hedef", "Optimizasyon hedefi", "choice", default="maksimum", choices=("maksimum", "minimum"))],
        submenu=T_MAKINE,
    ),
    AnalysisSpec(
        "taguchi", M_TARIM, "Taguchi Analizi (S/N Oranı)", _taguchi,
        [Param("yanit", "Yanıt sütunu", "column"),
         Param("faktorler", "Faktör sütunları", "columns"),
         Param("hedef", "S/N hedefi", "choice", default="larger", choices=("larger", "smaller", "nominal"))],
        submenu=T_MAKINE,
    ),
    # --- Tarım Branşları: Toprak Bilimi ---
    AnalysisSpec(
        "varyogram", M_TARIM, "Yarıvaryogram + Teorik Model", _varyogram,
        [Param("x", "X koordinatı", "column"),
         Param("y", "Y koordinatı", "column"),
         Param("deger", "Toprak özelliği", "column"),
         Param("lag", "Mesafe sınıfı sayısı", "int", default=10),
         Param("model", "Teorik model", "choice", default="spherical", choices=("spherical", "exponential", "gaussian"))],
        submenu=T_TOPRAK,
    ),
    AnalysisSpec(
        "kriging", M_TARIM, "Ordinary Kriging Enterpolasyonu", _kriging,
        [Param("x", "X koordinatı", "column"),
         Param("y", "Y koordinatı", "column"),
         Param("deger", "Toprak özelliği", "column"),
         Param("model", "Varyogram modeli", "choice", default="spherical", choices=("spherical", "exponential", "gaussian")),
         Param("izgara", "Izgara çözünürlüğü (N×N)", "int", default=15)],
        submenu=T_TOPRAK,
    ),
    # --- Tarım Branşları: Tarım Ekonomisi ---
    AnalysisSpec(
        "dea", M_TARIM, "DEA Etkinlik Analizi (CCR / BCC)", _dea,
        [Param("girdiler", "Girdi sütunları", "columns"),
         Param("ciktilar", "Çıktı sütunları", "columns"),
         Param("model", "DEA modeli", "choice", default="CCR", choices=("CCR", "BCC"))],
        submenu=T_EKONOMI,
    ),
    AnalysisSpec(
        "sfa", M_TARIM, "Stokastik Sınır Analizi (SFA)", _sfa,
        [Param("cikti", "Çıktı sütunu", "column"),
         Param("girdiler", "Girdi sütunları", "columns"),
         Param("log_donusum", "Log dönüşümü (Cobb-Douglas)", "bool", default=True)],
        submenu=T_EKONOMI,
    ),
    AnalysisSpec(
        "benimseme_logit", M_TARIM, "Teknoloji Benimseme (Logit / Probit)", _benimseme_logit,
        [Param("yanit", "Benimseme sütunu (0/1)", "column"),
         Param("degiskenler", "Açıklayıcılar", "columns"),
         Param("baglanti", "Bağlantı fonksiyonu", "choice", default="logit", choices=("logit", "probit"))],
        submenu=T_EKONOMI,
    ),
    AnalysisSpec(
        "kismi_butce", M_TARIM, "Kısmi Bütçe Analizi", _kismi_butce,
        [Param("ek_gelir", "Ek gelir", "numeric", default=10000.0),
         Param("azalan_maliyet", "Azalan maliyet", "numeric", default=2500.0),
         Param("ek_maliyet", "Ek maliyet", "numeric", default=6000.0),
         Param("azalan_gelir", "Azalan gelir", "numeric", default=0.0)],
        submenu=T_EKONOMI,
        requires_data=False,
    ),
]


def get_spec(key: str) -> AnalysisSpec:
    """Anahtar adına göre kayıtlı AnalysisSpec döndürür."""
    for spec in REGISTRY:
        if spec.key == key:
            return spec
    raise ValueError(f"Bilinmeyen analiz anahtarı: {key}")


def run_spec(key: str, df: pd.DataFrame, params: dict | None = None) -> dict:
    """Kayıtlı bir analiz/dönüşümü GUI olmadan (headless) çalıştırır."""
    spec = get_spec(key)
    return spec.run(df, dict(params or {}))


def format_result(obj, indent: int = 0) -> str:
    """dict/list/DataFrame/ndarray sonuçlarını okunabilir metne çevirir."""
    girinti = "  " * indent
    if isinstance(obj, pd.DataFrame):
        metin = obj.to_string(max_rows=30, max_cols=12)
        return "\n".join(f"{girinti}{s}" for s in metin.splitlines())
    if isinstance(obj, pd.Series):
        metin = obj.to_string(max_rows=30)
        return "\n".join(f"{girinti}{s}" for s in metin.splitlines())
    if isinstance(obj, np.ndarray):
        arr_str = np.array2string(obj, precision=4, threshold=40)
        return "\n".join(f"{girinti}{s}" for s in arr_str.splitlines())
    if isinstance(obj, dict):
        satirlar = []
        for anahtar, deger in obj.items():
            if isinstance(deger, (dict, list, pd.DataFrame, pd.Series, np.ndarray)):
                satirlar.append(f"{girinti}{anahtar}:")
                satirlar.append(format_result(deger, indent + 1))
            else:
                satirlar.append(f"{girinti}{anahtar}: {_skaler(deger)}")
        return "\n".join(satirlar)
    if isinstance(obj, (list, tuple)):
        if len(obj) > 40:
            kisalt = list(obj[:30]) + [f"... (+{len(obj) - 30} öğe daha)"]
            return format_result(kisalt, indent)
        return "\n".join(
            f"{girinti}- {format_result(o, 0).strip()}"
            if not isinstance(o, (dict, list, pd.DataFrame, pd.Series, np.ndarray))
            else format_result(o, indent + 1)
            for o in obj
        )
    return f"{girinti}{_skaler(obj)}"


def _skaler(deger) -> str:
    if isinstance(deger, (float, np.floating)):
        return f"{float(deger):.6g}"
    return str(deger)
