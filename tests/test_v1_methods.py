"""v1.0 çekirdek düzeltmeler ve yeni tarımsal istatistik yöntemleri testleri.

Kapsam:
- Split-Plot ANOVA (iki katmanlı hata yapısı: Hata(a) ve Hata(b))
- Ordinary Kriging & teorik varyogram uydurma (spherical/exponential/gaussian)
- Stokastik Sınır Analizi (SFA — yarı-normal MLE + Battese-Coelli etkinlik)
- İki örneklem boyutu formülü düzeltmesi (2× katsayısı) ve RNG izolasyonu
- AgristaData.export_excel ve Pandas 3/4 uyarısız kategorik tespiti
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from agrista.analysis import frequencies
from agrista.data import AgristaData, load_excel
from agrista.economics import stochastic_frontier
from agrista.experimental import ExperimentalDesign, split_plot_anova
from agrista.spatial import fit_variogram_model, ordinary_kriging


class TestSampleSizeAndDataFixes:
    def test_two_sample_size_matches_standard_formula(self):
        # delta=1, sd=2, alpha=0.05, power=0.80 -> ceil(2 * ((1.96+0.8416)*2)^2) = 63
        res = ExperimentalDesign.sample_size_calculation(mean_diff=1.0, std_dev=2.0)
        assert res["n_per_group"] == 63
        assert res["total_samples"] == 126
        assert res["effect_size"] == pytest.approx(0.5)

    def test_sample_size_validation(self):
        with pytest.raises(ValueError):
            ExperimentalDesign.sample_size_calculation(mean_diff=0.0, std_dev=1.0)
        with pytest.raises(ValueError):
            ExperimentalDesign.sample_size_calculation(mean_diff=1.0, std_dev=-1.0)
        with pytest.raises(ValueError):
            ExperimentalDesign.sample_size_calculation(mean_diff=1.0, std_dev=1.0, alpha=1.2)

    def test_export_excel_roundtrip(self, tmp_path):
        df = pd.DataFrame({"urun": ["buğday", "arpa"], "verim": [4.5, 3.8]})
        hedef = tmp_path / "cikti.xlsx"
        AgristaData(df).export_excel(str(hedef))
        loaded = load_excel(str(hedef))
        assert loaded.dataframe.shape == (2, 2)
        assert list(loaded.dataframe["urun"]) == ["buğday", "arpa"]

    def test_no_pandas4_warning_on_categorical_detection(self):
        df = pd.DataFrame({"urun": ["buğday", "arpa", "buğday"], "verim": [4.5, 3.8, 5.1]})
        with warnings.catch_warnings(record=True) as yakalanan:
            warnings.simplefilter("always")
            ad = AgristaData(df)
            assert "urun" in ad.metadata["categorical_columns"]
            freq = frequencies(df)
            assert "urun" in freq
        pandas4_uyari = [w for w in yakalanan if "Pandas4Warning" in w.category.__name__]
        assert pandas4_uyari == []


class TestSplitPlotAnova:
    def test_split_plot_design_generator(self):
        design = ExperimentalDesign.split_plot(["S1", "S2", "S3"], ["G1", "G2", "G3", "G4"], n_blocks=3)
        assert design["total_plots"] == 36
        df = design["dataframe"]
        assert set(df.columns) == {"parsel_no", "blok", "ana_parsel", "alt_parsel"}
        assert len(df) == 36

    def test_split_plot_ss_partition_and_two_error_strata(self):
        # Ana parsel (sulama) ve alt parsel (çeşit) belirgin etkiye sahip sentetik deneme
        rng = np.random.default_rng(77)
        rows = []
        block_eff = {"B1": -0.4, "B2": 0.0, "B3": 0.5, "B4": -0.1}
        main_eff = {"Kuru": 0.0, "Normal": 3.0, "Yogun": 6.0}
        sub_eff = {"C1": 0.0, "C2": 1.5, "C3": 3.0}
        for b, be in block_eff.items():
            for mp, me in main_eff.items():
                wp_err = rng.normal(0, 0.35)
                for sp, se in sub_eff.items():
                    inter = 1.2 if (mp == "Yogun" and sp == "C3") else 0.0
                    y = 10.0 + be + me + wp_err + se + inter + rng.normal(0, 0.15)
                    rows.append({"blok": b, "sulama": mp, "cesit": sp, "verim": y})
        df = pd.DataFrame(rows)
        res = split_plot_anova(df, "verim", "blok", "sulama", "cesit")

        tbl = res["anova_table"]
        # Kareler toplamı ayrıştırması tam toplamı vermeli
        ss_sum = (
            tbl["block"]["ss"]
            + tbl["main_plot"]["ss"]
            + tbl["error_a"]["ss"]
            + tbl["sub_plot"]["ss"]
            + tbl["interaction"]["ss"]
            + tbl["error_b"]["ss"]
        )
        assert ss_sum == pytest.approx(tbl["total"]["ss"], rel=1e-9)
        assert tbl["error_a"]["df"] == (4 - 1) * (3 - 1)
        assert tbl["error_b"]["df"] == 3 * (4 - 1) * (3 - 1)

        # Ana parsel F = MS_main / MS_error_a olmalı (MS_error_b DEĞİL!)
        assert tbl["main_plot"]["f_statistic"] == pytest.approx(
            tbl["main_plot"]["ms"] / tbl["error_a"]["ms"], rel=1e-9
        )
        assert tbl["sub_plot"]["f_statistic"] == pytest.approx(
            tbl["sub_plot"]["ms"] / tbl["error_b"]["ms"], rel=1e-9
        )
        assert tbl["main_plot"]["significant_at_005"] is True
        assert tbl["sub_plot"]["significant_at_005"] is True
        assert tbl["interaction"]["significant_at_005"] is True
        assert res["cv_main_plot_pct"] > 0
        assert res["cv_sub_plot_pct"] > 0

    def test_split_plot_unbalanced_raises(self):
        df = pd.DataFrame({
            "blok": ["B1", "B1", "B1", "B2", "B2"],
            "ana": ["A1", "A1", "A2", "A1", "A2"],
            "alt": ["S1", "S2", "S1", "S1", "S2"],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        with pytest.raises(ValueError, match="Dengeli"):
            split_plot_anova(df, "y", "blok", "ana", "alt")


class TestOrdinaryKriging:
    def test_fit_variogram_models(self):
        h = np.linspace(1, 30, 12)
        true_g = 0.2 + 1.8 * (1.0 - np.exp(-3.0 * h / 12.0))
        fit = fit_variogram_model(h, true_g, model="exponential")
        assert fit["r_squared"] > 0.99
        assert fit["nugget"] == pytest.approx(0.2, abs=0.1)
        assert fit["partial_sill"] == pytest.approx(1.8, abs=0.15)
        assert fit["range"] == pytest.approx(12.0, rel=0.15)

    def test_kriging_exact_interpolation_and_smooth_field(self):
        rng = np.random.default_rng(88)
        kx = rng.uniform(0, 100, 35)
        ky = rng.uniform(0, 100, 35)
        # Yumuşak mekânsal toprak pH yüzeyi
        kv = 6.0 + 0.015 * kx - 0.01 * ky + 0.3 * np.sin(kx / 25.0)

        # Bilinen noktalarda tam enterpolasyon kontrolü (noktasal mod)
        res_exact = ordinary_kriging(
            kx, ky, kv, kx[:5], ky[:5],
            model="spherical",
            variogram_params={"nugget": 0.0, "partial_sill": 0.5, "range": 40.0},
            grid=False,
        )
        assert res_exact["predictions"].shape == (5,)
        assert np.allclose(res_exact["predictions"], kv[:5], atol=1e-6)
        assert np.allclose(res_exact["variance"], 0.0, atol=1e-6)

        # 2D ızgara tahmini ve doğruluk kontrolü
        gx = np.linspace(10, 90, 8)
        gy = np.linspace(10, 90, 8)
        res = ordinary_kriging(kx, ky, kv, gx, gy, model="spherical")
        assert res["predictions"].shape == (8, 8)
        assert res["variance"].shape == (8, 8)
        assert np.all(res["variance"] >= 0.0)
        GX, GY = np.meshgrid(gx, gy)
        truth = 6.0 + 0.015 * GX - 0.01 * GY + 0.3 * np.sin(GX / 25.0)
        rmse = float(np.sqrt(np.mean((res["predictions"] - truth) ** 2)))
        assert rmse < 0.25


class TestStochasticFrontier:
    def test_sfa_recovers_frontier_and_inefficiency(self):
        rng = np.random.default_rng(99)
        n = 250
        emek = rng.uniform(2.0, 20.0, n)
        sermaye = rng.uniform(5.0, 50.0, n)
        v = rng.normal(0, 0.08, n)
        u = np.abs(rng.normal(0, 0.35, n))
        ln_y = 1.2 + 0.45 * np.log(emek) + 0.50 * np.log(sermaye) + v - u
        df = pd.DataFrame({
            "cikti": np.exp(ln_y),
            "emek": emek,
            "sermaye": sermaye,
        })

        res = stochastic_frontier(df, "cikti", ["emek", "sermaye"], log_transform=True)
        assert res["n_obs"] == n
        assert res["coefficients"]["ln_emek"] == pytest.approx(0.45, abs=0.08)
        assert res["coefficients"]["ln_sermaye"] == pytest.approx(0.50, abs=0.08)
        assert res["sigma_u"] > 0.15
        assert res["gamma"] > 0.5
        assert res["lr_test_inefficiency"]["significant_at_005"] is True
        assert 0.5 < res["mean_efficiency"] < 0.95
        # Etkinlik skorları (0, 1] aralığında ve gerçek exp(-u) ile güçlü pozitif korelasyonlu
        est_te = np.array([res["efficiencies"][str(i)] for i in range(n)])
        true_te = np.exp(-u)
        assert np.all((est_te > 0) & (est_te <= 1.0))
        assert np.corrcoef(est_te, true_te)[0, 1] > 0.85

    def test_sfa_nonpositive_log_raises(self):
        df = pd.DataFrame({"y": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                           "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]})
        with pytest.raises(ValueError, match="pozitif"):
            stochastic_frontier(df, "y", ["x"], log_transform=True)


class TestV1CliCommands:
    def test_splitplot_kriging_sfa_cli(self, tmp_path):
        from click.testing import CliRunner
        from agrista.cli import main as cli_main
        from agrista.gui.sample_datasets import (
            bolunmus_parsel_verisi,
            tarim_ekonomisi_verisi,
            toprak_mekansal_verisi,
        )

        runner = CliRunner()

        sp_csv = tmp_path / "sp.csv"
        bolunmus_parsel_verisi().to_csv(sp_csv, index=False)
        res_sp = runner.invoke(
            cli_main,
            ["splitplot", str(sp_csv), "--yanit", "verim", "--blok", "blok",
             "--ana", "sulama", "--alt", "cesit"],
        )
        assert res_sp.exit_code == 0
        assert "Split-Plot" in res_sp.output

        kr_csv = tmp_path / "kr.csv"
        toprak_mekansal_verisi().to_csv(kr_csv, index=False)
        res_kr = runner.invoke(
            cli_main,
            ["kriging", str(kr_csv), "--x", "coord_x", "--y", "coord_y",
             "--deger", "toprak_ph", "--izgara", "6"],
        )
        assert res_kr.exit_code == 0
        assert "Ordinary Kriging" in res_kr.output

        sfa_json = tmp_path / "sfa.json"
        tarim_ekonomisi_verisi().to_json(sfa_json, orient="records")
        res_sfa = runner.invoke(
            cli_main,
            ["sfa", str(sfa_json), "--cikti", "cikti_tl",
             "--girdiler", "emek_isgunu,sermaye_bin_tl,arazi_ha"],
        )
        assert res_sfa.exit_code == 0
        assert "SFA" in res_sfa.output
