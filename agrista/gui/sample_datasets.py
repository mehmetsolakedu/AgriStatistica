"""Agrista yerleşik örnek tarım veri setleri (deterministik)."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def ciftlik_verim_verisi(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Çiftlik verim, sulama, gübre, toprak ve ürün tipi veri seti."""
    rng = np.random.default_rng(seed)
    urunler = rng.choice(["Buğday", "Arpa", "Mısır", "Pamuk"], n)
    bolgeler = rng.choice(["İç Anadolu", "Ege", "Çukurova", "GAP"], n)
    sulama = np.round(rng.uniform(3000, 12000, n), 0)
    gubre = np.round(rng.uniform(50, 400, n), 1)
    toprak_ph = np.round(rng.uniform(5.6, 8.1, n), 2)
    yagis = np.round(rng.uniform(250, 780, n), 1)
    alan = np.round(rng.uniform(5, 150, n), 1)
    taban = {"Buğday": 4.2, "Arpa": 3.6, "Mısır": 7.0, "Pamuk": 2.6}
    verim = np.array([
        max(
            0.8,
            round(
                taban[u]
                + 0.0004 * s
                + 0.005 * g
                - 0.35 * abs(ph - 6.6)
                + rng.normal(0, 0.55),
                2,
            ),
        )
        for u, s, g, ph in zip(urunler, sulama, gubre, toprak_ph)
    ])
    benimseme = (verim + rng.normal(0, 0.8, n) > np.median(verim)).astype(int)
    return pd.DataFrame({
        "isletme_id": np.arange(1, n + 1),
        "urun": urunler,
        "bolge": bolgeler,
        "alan_ha": alan,
        "sulama_l_ha": sulama,
        "gubre_kg_ha": gubre,
        "yagis_mm": yagis,
        "toprak_ph": toprak_ph,
        "verim_ton_ha": verim,
        "damla_benimseme": benimseme,
    })


def bolunmus_parsel_verisi(seed: int = 77) -> pd.DataFrame:
    """Split-Plot / RCBD / Faktöriyel analizler için tarla denemesi verisi."""
    rng = np.random.default_rng(seed)
    blok_etki = {"B1": -0.3, "B2": 0.1, "B3": 0.4, "B4": -0.2}
    sulama_etki = {"Kuru": 0.0, "Normal": 2.4, "Yogun": 4.8}
    cesit_etki = {"Cesit_A": 0.0, "Cesit_B": 1.2, "Cesit_C": 2.3}
    rows = []
    for b, be in blok_etki.items():
        for s, se in sulama_etki.items():
            ana_hata = rng.normal(0, 0.25)
            for c, ce in cesit_etki.items():
                etkilesim = 0.9 if (s == "Yogun" and c == "Cesit_C") else 0.0
                verim = 5.0 + be + se + ana_hata + ce + etkilesim + rng.normal(0, 0.15)
                rows.append({
                    "blok": b,
                    "sulama": s,
                    "cesit": c,
                    "verim": round(float(verim), 3),
                    "protein_pct": round(float(11.5 + 0.3 * ce - 0.1 * se + rng.normal(0, 0.3)), 2),
                })
    return pd.DataFrame(rows)


def toprak_mekansal_verisi(n: int = 45, seed: int = 88) -> pd.DataFrame:
    """Yarıvaryogram, IDW ve Ordinary Kriging için toprak örneklemesi."""
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(0, 200, n), 1)
    y = np.round(rng.uniform(0, 200, n), 1)
    ph = np.round(6.1 + 0.008 * x - 0.005 * y + 0.35 * np.sin(x / 45.0) + rng.normal(0, 0.08, n), 2)
    organik = np.round(1.8 + 0.006 * y + 0.25 * np.cos(x / 50.0) + rng.normal(0, 0.1, n), 2)
    azot = np.round(65 + 0.15 * x + 0.12 * y + rng.normal(0, 4.0, n), 1)
    return pd.DataFrame({
        "ornek_no": np.arange(1, n + 1),
        "coord_x": x,
        "coord_y": y,
        "toprak_ph": ph,
        "organik_madde": organik,
        "azot_kg_ha": azot,
    })


def bitki_koruma_verisi(seed: int = 21) -> pd.DataFrame:
    """AUDPC, hastalık ilerlemesi ve Probit doz-yanıt örnek verisi."""
    rng = np.random.default_rng(seed)
    gunler = [0, 7, 14, 21, 28, 35, 42]
    dozlar = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    rows = []
    for i, (gun, doz) in enumerate(zip(gunler, dozlar)):
        siddet = round(float(85.0 / (1.0 + np.exp(-0.18 * (gun - 20))) + rng.normal(0, 1.5)), 2)
        siddet = max(0.5, min(99.0, siddet))
        toplam = 50
        p_olum = 1.0 / (1.0 + np.exp(-(np.log10(doz) - np.log10(4.5)) * 3.2))
        olen = int(np.clip(round(toplam * p_olum + rng.normal(0, 1.0)), 1, toplam - 1))
        rows.append({
            "gozlem": i + 1,
            "gun": float(gun),
            "hastalik_siddeti": siddet,
            "doz_ppm": float(doz),
            "olen_birey": olen,
            "toplam_birey": toplam,
            "canli_kalim_orani": round(1.0 - olen / toplam, 3),
        })
    return pd.DataFrame(rows)


def genotip_cevre_verisi(seed: int = 33) -> pd.DataFrame:
    """AMMI, GGE biplot ve stabilite analizi için çok lokasyonlu deneme."""
    rng = np.random.default_rng(seed)
    genotipler = [f"G{i}" for i in range(1, 7)]
    cevreler = ["Adana", "Konya", "Edirne", "Samsun", "Urfa", "İzmir"]
    g_eff = {"G1": 1.2, "G2": 0.4, "G3": -0.5, "G4": 0.8, "G5": -0.9, "G6": 0.0}
    e_eff = {"Adana": 1.5, "Konya": -0.8, "Edirne": 0.9, "Samsun": 0.4, "Urfa": -1.1, "İzmir": 0.3}
    rows = []
    for g in genotipler:
        for e in cevreler:
            inter = rng.normal(0, 0.5)
            verim = 5.5 + g_eff[g] + e_eff[e] + inter
            rows.append({
                "genotip": g,
                "cevre": e,
                "verim": round(float(verim), 3),
                "bin_tane_g": round(float(38 + 2.0 * g_eff[g] + rng.normal(0, 1.2)), 2),
                "bitki_boyu_cm": round(float(92 + 3.5 * e_eff[e] + rng.normal(0, 2.5)), 1),
            })
    return pd.DataFrame(rows)


def tarim_ekonomisi_verisi(n: int = 60, seed: int = 99) -> pd.DataFrame:
    """DEA, SFA ve teknoloji benimseme için tarım işletmeleri veri seti."""
    rng = np.random.default_rng(seed)
    emek = np.round(rng.uniform(3.0, 25.0, n), 2)
    sermaye = np.round(rng.uniform(10.0, 80.0, n), 2)
    arazi = np.round(rng.uniform(5.0, 60.0, n), 2)
    v = rng.normal(0, 0.08, n)
    u = np.abs(rng.normal(0, 0.32, n))
    cikti = np.round(np.exp(1.4 + 0.35 * np.log(emek) + 0.40 * np.log(sermaye) + 0.25 * np.log(arazi) + v - u), 2)
    egitim_yil = rng.integers(5, 16, n)
    benimseme = (0.25 * egitim_yil + 0.03 * arazi + rng.normal(0, 1.5, n) > 3.2).astype(int)
    return pd.DataFrame({
        "isletme": [f"ISL_{i:02d}" for i in range(1, n + 1)],
        "cikti_tl": cikti,
        "emek_isgunu": emek,
        "sermaye_bin_tl": sermaye,
        "arazi_ha": arazi,
        "egitim_yil": egitim_yil,
        "teknoloji_benimseme": benimseme,
    })


SAMPLE_DATASETS: dict[str, tuple[str, Callable[[], pd.DataFrame]]] = {
    "ciftlik_verim": ("Çiftlik Verim Verisi (100 satır)", ciftlik_verim_verisi),
    "bolunmus_parsel": ("Bölünmüş Parsel Tarla Denemesi (36 satır)", bolunmus_parsel_verisi),
    "toprak_mekansal": ("Toprak Mekânsal Örnekleme (45 nokta)", toprak_mekansal_verisi),
    "bitki_koruma": ("Bitki Koruma & Doz-Yanıt (7 seviye)", bitki_koruma_verisi),
    "genotip_cevre": ("Genotip × Çevre AMMI/GGE (36 satır)", genotip_cevre_verisi),
    "tarim_ekonomisi": ("Tarım İşletmeleri SFA/DEA (60 işletme)", tarim_ekonomisi_verisi),
}
