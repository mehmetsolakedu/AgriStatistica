"""
Agrista Experimental Design Module — Deneysel Tasarım
Agricultural experimental design tools and analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


class ExperimentalDesign:
    """Tarımsal deneysel tasarım araçları."""
    
    @staticmethod
    def random_complete_block(n_treatments: int, n_blocks: int,
                              seed: int | None = 42) -> dict:
        """Rastgele Tam Bloklama Deneyi (RCBD)."""
        treatments = [f"T{i+1}" for i in range(n_treatments)]

        # Her blokta tüm uygulamalar rastgele atanır
        assignments = {}
        rng = np.random.default_rng(seed)
        for block in range(1, n_blocks + 1):
            assignments[f"Blok_{block}"] = list(rng.permutation(treatments))

        return {
            "design": "RCBD",
            "n_treatments": n_treatments,
            "n_blocks": n_blocks,
            "total_plots": n_treatments * n_blocks,
            "assignments": assignments,
        }

    @staticmethod
    def latin_square(n: int, seed: int | None = 42) -> dict:
        """Latin Kare Deneyi."""
        treatments = [f"T{i+1}" for i in range(n)]

        # Latin kare oluştur (rastgele permütasyonlu döngüsel yaklaşım)
        square = []
        rng = np.random.default_rng(seed)
        perm = list(rng.permutation(n))

        for row in range(n):
            row_treatments = [treatments[(perm[i] + row) % n] for i in range(n)]
            square.append(row_treatments)

        return {
            "design": "Latin Square",
            "size": n,
            "n_treatments": n,
            "total_plots": n * n,
            "square": square,
        }

    @staticmethod
    def split_plot(main_treatments: list, sub_treatments: list,
                   n_blocks: int, seed: int | None = 42) -> dict:
        """Bölünmüş Parseller (Split-Plot) deney tasarımı üretici."""
        if len(main_treatments) < 2 or len(sub_treatments) < 2:
            raise ValueError("Ana parsel ve alt parsel için en az 2 seviye gerekli")
        if n_blocks < 2:
            raise ValueError("Bölünmüş parseller için en az 2 blok gerekli")
        rng = np.random.default_rng(seed)
        rows = []
        plot_no = 1
        for b in range(1, n_blocks + 1):
            main_order = list(rng.permutation(main_treatments))
            for mp in main_order:
                sub_order = list(rng.permutation(sub_treatments))
                for sp in sub_order:
                    rows.append({
                        "parsel_no": plot_no,
                        "blok": f"B{b}",
                        "ana_parsel": mp,
                        "alt_parsel": sp,
                    })
                    plot_no += 1
        df = pd.DataFrame(rows)
        return {
            "design": f"Split-Plot ({len(main_treatments)} × {len(sub_treatments)}, {n_blocks} blok)",
            "n_blocks": n_blocks,
            "n_main": len(main_treatments),
            "n_sub": len(sub_treatments),
            "total_plots": len(df),
            "dataframe": df,
        }
    
    @staticmethod
    def factorial_design(factors: dict[str, list]) -> pd.DataFrame:
        """Faktöriyel deney tasarımı.
        
        factors: {"faktör_adi": [seviye1, seviye2, ...]} formatında
        """
        from itertools import product
        
        factor_names = list(factors.keys())
        levels = list(factors.values())
        
        combinations = list(product(*levels))
        
        rows = []
        for combo in combinations:
            row = dict(zip(factor_names, combo))
            row["deney_no"] = len(rows) + 1
            rows.append(row)
        
        df = pd.DataFrame(rows)
        return {
            "design": f"Full Factorial ({' × '.join(str(len(lv)) for lv in levels)})",
            "n_factors": len(factor_names),
            "total_treatments": len(combinations),
            "factor_levels": factors,
            "dataframe": df,
        }
    
    @staticmethod
    def sample_size_calculation(
        mean_diff: float,
        std_dev: float,
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> dict:
        """Gerekli örneklem boyutu hesabı (bağımsız iki örneklem t-testi).

        n_per_group = ceil(2 * ((z_{1-alpha/2} + z_{power}) * sigma / |delta|)^2)
        """
        if mean_diff == 0:
            raise ValueError("Ortalama farkı (mean_diff) sıfır olamaz")
        if std_dev <= 0:
            raise ValueError("Standart sapma (std_dev) pozitif olmalı")
        if not (0 < alpha < 1) or not (0 < power < 1):
            raise ValueError("alpha ve power (0, 1) aralığında olmalı")

        z_alpha = stats.norm.ppf(1 - alpha / 2)
        z_beta = stats.norm.ppf(power)

        n_per_group = 2.0 * ((z_alpha + z_beta) * std_dev / abs(mean_diff)) ** 2
        n_per_group = int(np.ceil(n_per_group))

        return {
            "n_per_group": n_per_group,
            "total_samples": n_per_group * 2,
            "mean_difference": mean_diff,
            "std_deviation": std_dev,
            "alpha": alpha,
            "power": power,
            "effect_size": float(abs(mean_diff) / std_dev),
        }


class FieldTrialAnalyzer:
    """Tarla deneme analizi."""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data
    
    def rcbd_analysis(self, response_col: str, treatment_col: str, block_col: str) -> dict:
        """RCBD tasarımı için varyans analizi (bloklara göre düzeltilmiş uygulama etkisi)."""
        import statsmodels.api as sm
        from scipy import stats
        
        data = self.data[[response_col, treatment_col, block_col]].dropna()
        if len(data) == 0:
            raise ValueError("RCBD analizi için geçerli veri bulunamadı")
        
        # İki yönlü (etkileşimsiz) model: y ~ uygulama + blok
        treatment_terms = pd.get_dummies(data[treatment_col], prefix="T", drop_first=True).astype(float)
        block_terms = pd.get_dummies(data[block_col], prefix="B", drop_first=True).astype(float)
        y = data[response_col].astype(float)
        
        X_full = sm.add_constant(pd.concat([treatment_terms, block_terms], axis=1))
        X_reduced = sm.add_constant(block_terms)
        
        model_full = sm.OLS(y, X_full).fit()
        model_reduced = sm.OLS(y, X_reduced).fit()
        
        # Uygulama etkisi için kısmi F-testi
        df_diff = int(treatment_terms.shape[1])
        df_resid = int(model_full.df_resid)
        ss_diff = model_reduced.ssr - model_full.ssr
        f_stat = (ss_diff / df_diff) / (model_full.ssr / df_resid) if df_resid > 0 and model_full.ssr > 0 else float("nan")
        p_value = float(stats.f.sf(f_stat, df_diff, df_resid))
        
        # Grup istatistikleri
        treatment_stats = {}
        for treatment_name, group in data.groupby(treatment_col):
            values = group[response_col].values
            treatment_stats[treatment_name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "n": int(len(values)),
            }
        
        return {
            "f_statistic": float(f_stat),
            "p_value": p_value,
            "degrees_of_freedom_treatment": df_diff,
            "degrees_of_freedom_residual": df_resid,
            "significant_at_005": bool(p_value < 0.05),
            "treatment_statistics": treatment_stats,
        }
    
    def Duncan_test(self, response_col: str, treatment_col: str, alpha: float = 0.05) -> dict:
        """Duncan çoklu aralık testi (studentized range tabanlı)."""
        from agrista.analysis import posthoc_duncan

        duncan = posthoc_duncan(
            self.data, response_col, treatment_col, alpha=alpha,
        )
        groups = {}
        for name, group in self.data.groupby(treatment_col):
            values = group[response_col].dropna().to_numpy(dtype=float)
            if len(values) == 0:
                continue
            groups[name] = {
                "mean": float(np.mean(values)),
                "variance": float(np.var(values, ddof=1)) if len(values) > 1 else 0.0,
                "n": int(len(values)),
                "group": duncan["group_labels"].get(str(name), "-"),
            }

        sorted_means = sorted(groups.items(), key=lambda x: x[1]["mean"], reverse=True)
        result = dict(duncan)
        result["sorted_treatments"] = [(name, stats_) for name, stats_ in sorted_means]
        return result


def _partial_f_test(df: pd.DataFrame, response_col: str, factor_cols: list, target_factor: str) -> dict:
    """İki yönlü (etkileşimsiz) OLS modelinde tek faktör için kısmi F-testi."""
    data = df[[response_col] + factor_cols].dropna()
    if len(data) < len(factor_cols) + 2:
        raise ValueError("Analiz için yeterli veri yok")
    
    y = data[response_col].astype(float)
    all_terms = pd.DataFrame(index=data.index)
    target_terms = None
    for fc in factor_cols:
        dummies = pd.get_dummies(data[fc], prefix=str(fc), drop_first=True).astype(float)
        if fc == target_factor:
            target_terms = dummies
        all_terms = pd.concat([all_terms, dummies], axis=1)
    
    if target_terms is None or target_terms.shape[1] == 0:
        raise ValueError(f"'{target_factor}' faktöründe yeterli seviye yok")
    
    X_full = sm.add_constant(all_terms)
    X_reduced = sm.add_constant(all_terms.drop(columns=target_terms.columns))
    
    model_full = sm.OLS(y, X_full).fit()
    model_reduced = sm.OLS(y, X_reduced).fit()
    
    df_diff = int(target_terms.shape[1])
    df_resid = int(model_full.df_resid)
    if df_resid <= 0 or model_full.ssr <= 0:
        raise ValueError("Hata serbestlik derecesi kalmadı; daha fazla veri gerekli")
    
    ss_diff = max(model_reduced.ssr - model_full.ssr, 0.0)
    f_stat = (ss_diff / df_diff) / (model_full.ssr / df_resid)
    p_value = float(stats.f.sf(f_stat, df_diff, df_resid))
    
    return {
        "f_statistic": float(f_stat),
        "p_value": p_value,
        "degrees_of_freedom": df_diff,
        "degrees_of_freedom_residual": df_resid,
        "significant_at_005": bool(p_value < 0.05),
    }


def latin_square_anova(data: pd.DataFrame, response_col: str, row_col: str, col_col: str, treatment_col: str) -> dict:
    """Latin kare tasarımı varyans analizi (satır + sütun + uygulama etkileri).
    
    Uygulama etkisi, satır ve sütun bloklama faktörlerine göre düzeltilmiş
    kısmi F-testi ile sınanır.
    """
    factor_cols = [row_col, col_col, treatment_col]
    treatment_result = _partial_f_test(data, response_col, factor_cols, treatment_col)
    
    treatment_stats = {}
    valid = data[[response_col, treatment_col]].dropna()
    for name, group in valid.groupby(treatment_col):
        values = group[response_col].to_numpy(dtype=float)
        treatment_stats[str(name)] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n": int(len(values)),
        }
    
    return {
        "design": "Latin Square",
        "treatment_effect": treatment_result,
        "treatment_statistics": treatment_stats,
    }


def factorial_anova(data: pd.DataFrame, response_col: str, factors: list) -> dict:
    """Faktöriyel tasarım varyans analizi (ana etkiler + tüm ikili etkileşimler).
    
    Dengeli veya dengesiz verilerde Tip II benzeri kısmi F-testleri kullanılır.
    """
    if len(factors) < 2:
        raise ValueError("Faktöriyel analiz için en az 2 faktör gerekli")
    
    work = data[[response_col] + list(factors)].dropna()
    if len(work) == 0:
        raise ValueError("Analiz için geçerli veri bulunamadı")
    
    y = work[response_col].astype(float)
    
    # Ana etkiler için kukla terimler
    main_terms = {}
    for fc in factors:
        main_terms[fc] = pd.get_dummies(work[fc], prefix=str(fc), drop_first=True).astype(float)
    
    # İkili etkileşim terimleri
    interaction_terms = {}
    for i in range(len(factors)):
        for j in range(i + 1, len(factors)):
            fa, fb = factors[i], factors[j]
            inter = main_terms[fa].values[:, :, None] * main_terms[fb].values[:, None, :]
            cols = [f"{fa}:{fb}:{ca}x{cb}" for ca in main_terms[fa].columns for cb in main_terms[fb].columns]
            interaction_terms[(fa, fb)] = pd.DataFrame(
                inter.reshape(len(work), -1), columns=cols, index=work.index
            )
    
    all_terms = pd.concat(list(main_terms.values()) + list(interaction_terms.values()), axis=1)
    
    def partial_f(term_df: pd.DataFrame) -> dict:
        X_full = sm.add_constant(all_terms)
        X_red = sm.add_constant(all_terms.drop(columns=term_df.columns))
        m_full = sm.OLS(y, X_full).fit()
        m_red = sm.OLS(y, X_red).fit()
        df_diff = int(term_df.shape[1])
        df_resid = int(m_full.df_resid)
        if df_resid <= 0 or m_full.ssr <= 0:
            return {"f_statistic": float("nan"), "p_value": float("nan"),
                    "degrees_of_freedom": df_diff, "significant_at_005": False}
        ss_diff = max(m_red.ssr - m_full.ssr, 0.0)
        f_stat = (ss_diff / df_diff) / (m_full.ssr / df_resid)
        p_val = float(stats.f.sf(f_stat, df_diff, df_resid))
        return {
            "f_statistic": float(f_stat),
            "p_value": p_val,
            "degrees_of_freedom": df_diff,
            "significant_at_005": bool(p_val < 0.05),
        }
    
    main_effects = {fc: partial_f(main_terms[fc]) for fc in factors}
    interactions = {
        f"{fa} × {fb}": partial_f(term_df)
        for (fa, fb), term_df in interaction_terms.items()
    }
    
    # Hücre ortalamaları
    cell_means = work.groupby(list(factors))[response_col].agg(["mean", "std", "count"])
    
    return {
        "design": f"Factorial ({' × '.join(str(work[fc].nunique()) for fc in factors)})",
        "n_obs": int(len(work)),
        "main_effects": main_effects,
        "interactions": interactions,
        "cell_means": cell_means.reset_index().to_dict(orient="records"),
    }


def split_plot_anova(
    data: pd.DataFrame,
    response_col: str,
    block_col: str,
    main_plot_col: str,
    sub_plot_col: str,
) -> dict:
    """Bölünmüş Parseller (Split-Plot RCBD) varyans analizi.

    İki katmanlı hata yapısı (Gomez & Gomez, 1984):
      - Ana parsel etkisi Hata(a) = Blok × Ana Parsel'e karşı sınanır.
      - Alt parsel ve Ana × Alt etkileşimi Hata(b) (artık) üzerine sınanır.
    """
    req_cols = [response_col, block_col, main_plot_col, sub_plot_col]
    missing = [c for c in req_cols if c not in data.columns]
    if missing:
        raise ValueError(f"Sütunlar bulunamadı: {missing}")

    work = data[req_cols].dropna().copy()
    work[response_col] = work[response_col].astype(float)

    n_blocks = int(work[block_col].nunique())
    n_main = int(work[main_plot_col].nunique())
    n_sub = int(work[sub_plot_col].nunique())
    if n_blocks < 2 or n_main < 2 or n_sub < 2:
        raise ValueError(
            "Bölünmüş parseller için en az 2 blok, 2 ana parsel ve 2 alt parsel gerekli"
        )

    cell_counts = work.groupby(
        [block_col, main_plot_col, sub_plot_col], observed=True
    ).size()
    expected_cells = n_blocks * n_main * n_sub
    if len(cell_counts) != expected_cells or cell_counts.nunique() != 1:
        raise ValueError(
            "Dengeli tam bölünmüş parseller tasarımı bekleniyor "
            "(eksik veya dengesiz hücreler için mixed_model / glmm kullanın)"
        )

    m = int(cell_counts.iloc[0])
    n_total = len(work)
    y = work[response_col].to_numpy(dtype=float)
    grand_mean = float(np.mean(y))
    ss_total = float(np.sum((y - grand_mean) ** 2))

    # Ana parsel katmanı
    block_means = work.groupby(block_col, observed=True)[response_col].mean()
    main_means = work.groupby(main_plot_col, observed=True)[response_col].mean()
    wp_means = work.groupby([block_col, main_plot_col], observed=True)[response_col].mean()

    ss_block = float(n_main * n_sub * m * np.sum((block_means - grand_mean) ** 2))
    ss_main = float(n_blocks * n_sub * m * np.sum((main_means - grand_mean) ** 2))
    ss_wp_total = float(n_sub * m * np.sum((wp_means - grand_mean) ** 2))
    ss_error_a = max(ss_wp_total - ss_block - ss_main, 0.0)

    # Alt parsel katmanı
    sub_means = work.groupby(sub_plot_col, observed=True)[response_col].mean()
    ab_means = work.groupby([main_plot_col, sub_plot_col], observed=True)[response_col].mean()
    ss_sub = float(n_blocks * n_main * m * np.sum((sub_means - grand_mean) ** 2))
    ss_ab_total = float(n_blocks * m * np.sum((ab_means - grand_mean) ** 2))
    ss_inter = max(ss_ab_total - ss_main - ss_sub, 0.0)
    ss_error_b = max(ss_total - ss_wp_total - ss_sub - ss_inter, 0.0)

    df_block = n_blocks - 1
    df_main = n_main - 1
    df_error_a = (n_blocks - 1) * (n_main - 1)
    df_sub = n_sub - 1
    df_inter = (n_main - 1) * (n_sub - 1)
    df_error_b = n_total - 1 - df_block - df_main - df_error_a - df_sub - df_inter

    ms_block = ss_block / df_block
    ms_main = ss_main / df_main
    ms_error_a = ss_error_a / df_error_a
    ms_sub = ss_sub / df_sub
    ms_inter = ss_inter / df_inter
    ms_error_b = ss_error_b / df_error_b if df_error_b > 0 else float("nan")

    def _f_row(ss, df_num, ms_num, ms_den, df_den):
        if ms_den is None or df_den is None or df_den <= 0 or not np.isfinite(ms_den):
            return {"ss": ss, "df": int(df_num), "ms": ms_num,
                    "f_statistic": None, "p_value": None, "significant_at_005": None}
        if ms_den == 0:
            f_val = float("inf") if ms_num > 0 else 0.0
            p_val = 0.0 if ms_num > 0 else 1.0
        else:
            f_val = float(ms_num / ms_den)
            p_val = float(stats.f.sf(f_val, df_num, df_den))
        return {
            "ss": float(ss),
            "df": int(df_num),
            "ms": float(ms_num),
            "f_statistic": f_val,
            "p_value": p_val,
            "significant_at_005": bool(p_val < 0.05),
        }

    anova_table = {
        "block": _f_row(ss_block, df_block, ms_block, ms_error_a, df_error_a),
        "main_plot": _f_row(ss_main, df_main, ms_main, ms_error_a, df_error_a),
        "error_a": {"ss": float(ss_error_a), "df": int(df_error_a), "ms": float(ms_error_a)},
        "sub_plot": _f_row(ss_sub, df_sub, ms_sub, ms_error_b, df_error_b),
        "interaction": _f_row(ss_inter, df_inter, ms_inter, ms_error_b, df_error_b),
        "error_b": {"ss": float(ss_error_b), "df": int(df_error_b), "ms": float(ms_error_b)},
        "total": {"ss": float(ss_total), "df": int(n_total - 1)},
    }

    cv_a = float(np.sqrt(ms_error_a) / abs(grand_mean) * 100) if grand_mean != 0 else float("inf")
    cv_b = (
        float(np.sqrt(ms_error_b) / abs(grand_mean) * 100)
        if grand_mean != 0 and np.isfinite(ms_error_b)
        else float("inf")
    )

    cell_means = (
        work.groupby([main_plot_col, sub_plot_col], observed=True)[response_col]
        .agg(["mean", "std", "count"])
        .reset_index()
        .to_dict(orient="records")
    )

    return {
        "design": f"Split-Plot ({n_main} × {n_sub}, {n_blocks} blok)",
        "n_obs": int(n_total),
        "n_blocks": n_blocks,
        "n_main": n_main,
        "n_sub": n_sub,
        "grand_mean": grand_mean,
        "cv_main_plot_pct": cv_a,
        "cv_sub_plot_pct": cv_b,
        "anova_table": anova_table,
        "main_plot_means": {str(k): float(v) for k, v in main_means.items()},
        "sub_plot_means": {str(k): float(v) for k, v in sub_means.items()},
        "cell_means": cell_means,
    }
