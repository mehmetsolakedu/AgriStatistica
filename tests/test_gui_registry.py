"""Agrista GUI analiz kaydı, adaptörler ve AnalysisDialog testleri."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def df():
    rng = np.random.default_rng(3)
    n = 60
    grup = rng.choice(["A", "B"], n)
    etki = np.where(grup == "A", 0.0, 2.0)
    return pd.DataFrame({
        "grup": grup,
        "verim": 10 + etki + rng.normal(0, 1, n),
        "nem": rng.uniform(20, 80, n),
        "once": rng.normal(5, 1, n),
        "sonra": rng.normal(6, 1, n),
        "zaman": np.tile([1, 2, 3, 4], 15).astype(float),
        "siddet": rng.uniform(0, 100, n),
        "gercek": rng.integers(0, 2, n),
        "skor": rng.uniform(0, 1, n),
        "olay": rng.integers(0, 2, n),
        "sure": rng.exponential(10, n),
    })


class TestKayitButunlugu:
    def test_kapsamli_kayit_sayisi(self):
        from agrista.gui.registry import REGISTRY
        assert len(REGISTRY) >= 80

    def test_key_benzersiz(self):
        from agrista.gui.registry import REGISTRY
        keyler = [s.key for s in REGISTRY]
        assert len(keyler) == len(set(keyler))

    def test_tum_param_turleri_gecerli(self):
        from agrista.gui.registry import REGISTRY
        gecerli = {"column", "columns", "numeric", "int", "choice", "text", "bool"}
        for spec in REGISTRY:
            for prm in spec.params:
                assert prm.kind in gecerli, f"{spec.key}.{prm.name}: {prm.kind}"

    def test_adaptor_parametre_ve_import_tutarliligi(self):
        import inspect
        import re
        from agrista.gui.registry import REGISTRY

        for spec in REGISTRY:
            src = inspect.getsource(spec.run)
            pnames = {p.name for p in spec.params}
            used = set(re.findall(r'p\[["\']([^"\']+)["\']\]', src))
            used |= set(re.findall(r'p\.get\(["\']([^"\']+)["\']', src))
            used |= set(re.findall(r'_kolonlar\(p,\s*["\']([^"\']+)["\']', src))
            assert used == pnames, f"{spec.key}: eksik={used - pnames}, fazla={pnames - used}"
            for m in re.finditer(r"from (agrista[\w.]*) import ([^\n]+)", src):
                mod_name = m.group(1)
                names = [n.strip() for n in m.group(2).split(",")]
                mod = __import__(mod_name, fromlist=names)
                for n in names:
                    assert hasattr(mod, n), f"{spec.key}: {mod_name}.{n} yok"

    def test_format_result_dataframe_ve_ndarray(self):
        from agrista.gui.registry import format_result
        res = format_result({
            "tablo": pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]}),
            "dizi": np.array([1.0, 2.0, 3.0]),
        })
        assert "tablo:" in res and "dizi:" in res


class TestAdaptorler:
    def _calistir(self, key, df, p):
        from agrista.gui.registry import REGISTRY
        spec = next(s for s in REGISTRY if s.key == key)
        return spec.run(df, p)

    def test_betimsel(self, df):
        res = self._calistir("betimsel", df, {"kolonlar": "verim,nem"})
        assert "verim" in res and "count" in res["verim"]

    def test_frekans(self, df):
        res = self._calistir("frekans", df, {"kolonlar": "grup"})
        assert res

    def test_capraz(self, df):
        res = self._calistir("capraz", df, {"satir": "grup", "sutun": "gercek"})
        assert res

    def test_tek_orneklem(self, df):
        res = self._calistir("tek_orneklem_t", df, {"kolon": "verim", "deger": 10.0})
        assert "p_value" in res

    def test_bagimsiz_t(self, df):
        res = self._calistir("bagimsiz_t", df, {"yanit": "verim", "grup": "grup"})
        assert res["p_value"] < 0.05

    def test_eslestirilmis_t(self, df):
        res = self._calistir("eslestirilmis_t", df, {"once": "once", "sonra": "sonra"})
        assert "p_value" in res

    def test_anova_tukey_ve_duncan(self, df):
        res = self._calistir("anova_tukey", df, {"yanit": "verim", "grup": "grup"})
        assert "anova" in res and "tukey" in res
        dunc = self._calistir("duncan", df, {"yanit": "verim", "grup": "grup"})
        assert dunc

    def test_glm_ve_coklu_reg(self, df):
        res = self._calistir("glm_univariate", df, {"yanit": "verim", "faktorler": "grup", "ss_tipi": "3"})
        assert res["model"] == "GLM Univariate"
        reg = self._calistir("coklu_reg", df, {"yanit": "verim", "degiskenler": "nem,once"})
        assert "r_squared" in reg

    def test_nonparam_ve_korelasyon(self, df):
        assert "p_value" in self._calistir("mann_whitney", df, {"yanit": "verim", "grup": "grup"})
        assert "p_value" in self._calistir("kruskal_wallis", df, {"yanit": "verim", "grup": "grup"})
        assert self._calistir("korelasyon", df, {"yontem": "spearman"})

    def test_roc_ve_kaplan_meier(self, df):
        assert "auc" in self._calistir("roc", df, {"gercek": "gercek", "skor": "skor"})
        assert "survival" in self._calistir("kaplan_meier", df, {"zaman": "sure", "olay": "olay"})

    def test_donusum_compute_ve_sirala(self, df):
        res = self._calistir("compute", df, {"yeni_sutun": "toplam", "ifade": "verim + nem"})
        assert "toplam" in res["dataframe"].columns
        res_s = self._calistir("sirala", df, {"kolonlar": "verim", "yon": "azalan"})
        assert res_s["dataframe"]["verim"].iloc[0] >= res_s["dataframe"]["verim"].iloc[-1]

    def test_tarim_branslari_uc_tan_uca(self):
        from agrista.gui.sample_datasets import (
            bitki_koruma_verisi,
            bolunmus_parsel_verisi,
            genotip_cevre_verisi,
            tarim_ekonomisi_verisi,
            toprak_mekansal_verisi,
        )
        # Split-Plot ANOVA
        sp = self._calistir(
            "split_plot",
            bolunmus_parsel_verisi(),
            {"yanit": "verim", "blok": "blok", "ana_parsel": "sulama", "alt_parsel": "cesit"},
        )
        assert sp["anova_table"]["main_plot"]["significant_at_005"] is True

        # Bitki koruma: AUDPC & Probit LC50
        bk = bitki_koruma_verisi()
        assert self._calistir("audpc", bk, {"zaman": "gun", "siddet": "hastalik_siddeti"})["audpc"] > 0
        assert self._calistir("probit_lc50", bk, {"doz": "doz_ppm", "olen": "olen_birey", "toplam": "toplam_birey", "log_doz": True})["lc50"] > 0

        # Tarla bitkileri: AMMI & GGE & Stabilite
        gc = genotip_cevre_verisi()
        assert "ipca" in str(self._calistir("ammi", gc, {"genotip": "genotip", "cevre": "cevre", "yanit": "verim", "n_ipca": 2})).lower()
        assert self._calistir("stabilite", gc, {"genotip": "genotip", "cevre": "cevre", "yanit": "verim"})

        # Toprak bilimi: Varyogram & Ordinary Kriging
        tm = toprak_mekansal_verisi()
        assert "teorik_model" in self._calistir("varyogram", tm, {"x": "coord_x", "y": "coord_y", "deger": "toprak_ph", "lag": 8, "model": "spherical"})
        kr = self._calistir("kriging", tm, {"x": "coord_x", "y": "coord_y", "deger": "toprak_ph", "model": "spherical", "izgara": 6})
        assert kr["bilinen_nokta_sayisi"] == len(tm)

        # Tarım ekonomisi: SFA & DEA & Kısmi bütçe
        te = tarim_ekonomisi_verisi()
        sfa_res = self._calistir("sfa", te, {"cikti": "cikti_tl", "girdiler": "emek_isgunu,sermaye_bin_tl,arazi_ha", "log_donusum": True})
        assert 0.3 < sfa_res["mean_efficiency"] < 1.0
        dea_res = self._calistir("dea", te.head(15), {"girdiler": "emek_isgunu,sermaye_bin_tl", "ciktilar": "cikti_tl", "model": "CCR"})
        assert dea_res["n_dmu"] == 15
        kb = self._calistir("kismi_butce", pd.DataFrame(), {"ek_gelir": 10000, "azalan_maliyet": 2000, "ek_maliyet": 5000, "azalan_gelir": 0})
        assert kb["profitable"] is True

        # Örneklem boyutu (verisiz)
        ss = self._calistir("sample_size", pd.DataFrame(), {"fark": 1.0, "std": 2.0, "alpha": 0.05, "guc": 0.80})
        assert ss["n_per_group"] == 63

    def test_eksik_sutun_hatasi(self, df):
        with pytest.raises(ValueError):
            self._calistir("betimsel", df, {"kolonlar": "yok"})


class TestAnalysisDialog:
    def test_form_alanlari(self, qtbot, df):
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY
        spec = next(s for s in REGISTRY if s.key == "tek_orneklem_t")
        dlg = AnalysisDialog(spec, df)
        qtbot.addWidget(dlg)
        assert dlg.windowTitle() == "Tek örneklem t-testi"
        degerler = dlg.degerler()
        assert "kolon" in degerler and "deger" in degerler

    def test_kolon_secenekleri_veriden(self, qtbot, df):
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY
        spec = next(s for s in REGISTRY if s.key == "tek_orneklem_t")
        dlg = AnalysisDialog(spec, df)
        qtbot.addWidget(dlg)
        assert dlg.widget("kolon").count() == len(df.columns)

    def test_coklu_sutun_listesi_secimi(self, qtbot, df):
        from PySide6.QtCore import Qt
        from agrista.gui.analysis_dialog import AnalysisDialog
        from agrista.gui.registry import REGISTRY
        spec = next(s for s in REGISTRY if s.key == "coklu_reg")
        dlg = AnalysisDialog(spec, df)
        qtbot.addWidget(dlg)
        liste = dlg.widget("degiskenler")
        liste.item(1).setCheckState(Qt.Checked)
        liste.item(2).setCheckState(Qt.Checked)
        secilen = dlg.degerler()["degiskenler"].split(",")
        assert len(secilen) == 2
