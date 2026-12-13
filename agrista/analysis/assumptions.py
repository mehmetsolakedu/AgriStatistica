"""Otomatik Varsayım Bekçisi (Assumption Guardrail) — parametrik test tanı katmanı.

Parametrik analizler (t-testleri, ANOVA, RCBD, Faktöriyel, Split-Plot, OLS)
çalıştırıldığında artık normalliği (Shapiro-Wilk) ve varyans homojenliği
(Levene / Breusch-Pagan) denetimlerini otomatik uygular; ihlal varsa
Agrista içindeki parametrik olmayan veya sağlam eşdeğer yöntemi önerir.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

PARAMETRIC_KEYS = frozenset({
    "tek_orneklem_t",
    "bagimsiz_t",
    "eslestirilmis_t",
    "anova_tukey",
    "duncan",
    "rcbd_anova",
    "factorial",
    "split_plot",
    "basit_reg",
    "coklu_reg",
})


def _shapiro_safe(values: np.ndarray, alpha: float = 0.05) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return {"test": "Shapiro-Wilk", "n": n, "statistic": None, "p_value": None, "passed": True, "note": "n < 3"}
    if float(np.ptp(arr)) == 0.0:
        return {"test": "Shapiro-Wilk", "n": n, "statistic": 1.0, "p_value": 1.0, "passed": True, "note": "sabit"}
    if n > 5000:
        rng = np.random.default_rng(42)
        arr = rng.choice(arr, size=5000, replace=False)
    stat, p_val = stats.shapiro(arr)
    return {
        "test": "Shapiro-Wilk",
        "n": int(n),
        "statistic": float(stat),
        "p_value": float(p_val),
        "passed": bool(p_val >= alpha),
    }


def _levene_safe(groups: list[np.ndarray], alpha: float = 0.05) -> dict:
    clean = [np.asarray(g, dtype=float) for g in groups]
    clean = [g[np.isfinite(g)] for g in clean if len(g[np.isfinite(g)]) >= 2]
    if len(clean) < 2:
        return {"test": "Levene", "statistic": None, "p_value": None, "passed": True, "note": "yetersiz grup"}
    if all(float(np.ptp(g)) == 0.0 for g in clean):
        return {"test": "Levene", "statistic": 0.0, "p_value": 1.0, "passed": True}
    stat, p_val = stats.levene(*clean)
    return {
        "test": "Levene",
        "statistic": float(stat),
        "p_value": float(p_val),
        "passed": bool(p_val >= alpha),
    }


def _kolon_listesi(params: dict, key: str) -> list[str]:
    ham = params.get(key) or ""
    return [c.strip() for c in str(ham).split(",") if c.strip()]


def _recommendation_text(test_key: str, norm_ok: bool, homo_ok: bool, lang: str = "tr") -> str:
    if norm_ok and homo_ok:
        return (
            "Parametrik varsayımlar (normallik ve varyans homojenliği) karşılandı."
            if lang == "tr"
            else "Parametric assumptions (normality and homoscedasticity) are satisfied."
        )

    issues_tr, issues_en = [], []
    if not norm_ok:
        issues_tr.append("normallik (Shapiro-Wilk p < 0.05)")
        issues_en.append("normality (Shapiro-Wilk p < 0.05)")
    if not homo_ok:
        issues_tr.append("varyans homojenliği (p < 0.05)")
        issues_en.append("homoscedasticity (p < 0.05)")

    alt_map = {
        "tek_orneklem_t": (
            "Bootstrap güven aralığı veya Wilcoxon işaretli sıra testi önerilir.",
            "Consider Bootstrap CI or Wilcoxon signed-rank test.",
        ),
        "bagimsiz_t": (
            "Mann-Whitney U testi önerilir.",
            "Consider Mann-Whitney U test.",
        ),
        "eslestirilmis_t": (
            "Wilcoxon işaretli sıra testi önerilir.",
            "Consider Wilcoxon signed-rank test.",
        ),
        "anova_tukey": (
            "Kruskal-Wallis testi veya veri dönüşümü (log/karekök) önerilir.",
            "Consider Kruskal-Wallis test or data transformation (log/sqrt).",
        ),
        "duncan": (
            "Kruskal-Wallis testi veya veri dönüşümü (log/karekök) önerilir.",
            "Consider Kruskal-Wallis test or data transformation (log/sqrt).",
        ),
        "rcbd_anova": (
            "Dönüşüm (Compute: log/sqrt), Friedman testi veya GLMM değerlendirilmelidir.",
            "Consider transformation (Compute: log/sqrt), Friedman test, or GLMM.",
        ),
        "factorial": (
            "Dönüşüm (Compute: log/sqrt) veya uygun aileli GLMM değerlendirilmelidir.",
            "Consider transformation (Compute: log/sqrt) or GLMM with an appropriate family.",
        ),
        "split_plot": (
            "Dönüşüm (Compute: log/sqrt) veya rastgele etkili GLMM/LMM değerlendirilmelidir.",
            "Consider transformation (Compute: log/sqrt) or mixed-effects GLMM/LMM.",
        ),
        "basit_reg": (
            "Ağırlıklı EKK (WLS), Spearman korelasyonu veya Bootstrap değerlendirilmelidir.",
            "Consider WLS regression, Spearman correlation, or Bootstrap.",
        ),
        "coklu_reg": (
            "Dönüşüm, robust/GEE veya Bootstrap güven aralıkları değerlendirilmelidir.",
            "Consider transformation, GEE with robust SE, or Bootstrap inference.",
        ),
    }
    tr_alt, en_alt = alt_map.get(
        test_key,
        ("Parametrik olmayan eşdeğer yöntem değerlendirilmelidir.", "Consider a non-parametric alternative."),
    )
    if lang == "en":
        return f"Assumption warning ({', '.join(issues_en)}). {en_alt}"
    return f"Varsayım uyarısı ({', '.join(issues_tr)}). {tr_alt}"


def check_parametric_assumptions(
    test_key: str,
    df: pd.DataFrame,
    params: dict,
    alpha: float = 0.05,
    lang: str = "tr",
) -> dict | None:
    """Parametrik testler için otomatik varsayım denetimi döndürür.

    Desteklenmeyen (parametrik olmayan veya dönüşüm) anahtarlar için None döner.
    """
    if test_key not in PARAMETRIC_KEYS or df is None or df.empty:
        return None

    norm = None
    homo = None

    try:
        if test_key == "tek_orneklem_t":
            norm = _shapiro_safe(df[params["kolon"]].to_numpy(dtype=float), alpha)

        elif test_key == "eslestirilmis_t":
            alt = df[[params["once"], params["sonra"]]].dropna()
            fark = alt[params["sonra"]].to_numpy(dtype=float) - alt[params["once"]].to_numpy(dtype=float)
            norm = _shapiro_safe(fark, alpha)

        elif test_key in ("bagimsiz_t", "anova_tukey", "duncan"):
            yanit, grup = params["yanit"], params["grup"]
            alt = df[[yanit, grup]].dropna()
            gruplar = [
                g[yanit].to_numpy(dtype=float)
                for _, g in alt.groupby(grup, observed=True)
                if len(g) > 0
            ]
            if test_key == "bagimsiz_t":
                gruplar = gruplar[:2]
            artiklar = np.concatenate([g - np.mean(g) for g in gruplar]) if gruplar else np.array([])
            norm = _shapiro_safe(artiklar, alpha)
            homo = _levene_safe(gruplar, alpha)

        elif test_key in ("rcbd_anova", "factorial", "split_plot"):
            yanit = params["yanit"]
            if test_key == "rcbd_anova":
                fakt = [params["uygulama"], params["blok"]]
                grup_kol = params["uygulama"]
            elif test_key == "split_plot":
                fakt = [params["blok"], params["ana_parsel"], params["alt_parsel"]]
                grup_kol = params["ana_parsel"]
            else:
                fakt = _kolon_listesi(params, "faktorler")
                grup_kol = fakt[0] if fakt else None

            alt = df[[yanit] + fakt].dropna()
            y = alt[yanit].astype(float)
            X = pd.concat(
                [pd.get_dummies(alt[c], prefix=str(c), drop_first=True).astype(float) for c in fakt],
                axis=1,
            )
            fit = sm.OLS(y, sm.add_constant(X)).fit()
            norm = _shapiro_safe(fit.resid.to_numpy(dtype=float), alpha)
            if grup_kol:
                gruplar = [g[yanit].to_numpy(dtype=float) for _, g in alt.groupby(grup_kol, observed=True)]
                homo = _levene_safe(gruplar, alpha)

        elif test_key in ("basit_reg", "coklu_reg"):
            if test_key == "basit_reg":
                x_cols = [params["x"]]
                y_col = params["y"]
            else:
                x_cols = _kolon_listesi(params, "degiskenler")
                y_col = params["yanit"]
            alt = df[[y_col] + x_cols].dropna().astype(float)
            X = sm.add_constant(alt[x_cols])
            fit = sm.OLS(alt[y_col], X).fit()
            norm = _shapiro_safe(fit.resid.to_numpy(dtype=float), alpha)
            if len(alt) > X.shape[1] + 2:
                bp_stat, bp_p, _, _ = het_breuschpagan(fit.resid, fit.model.exog)
                homo = {
                    "test": "Breusch-Pagan",
                    "statistic": float(bp_stat),
                    "p_value": float(bp_p),
                    "passed": bool(bp_p >= alpha),
                }
    except Exception:
        return None

    if norm is None:
        return None

    norm_ok = bool(norm.get("passed", True))
    homo_ok = bool(homo.get("passed", True)) if homo is not None else True
    all_ok = norm_ok and homo_ok

    out = {
        "status": "OK" if all_ok else "WARNING",
        "all_passed": all_ok,
        "normality": norm,
    }
    if homo is not None:
        out["homogeneity"] = homo
    out["recommendation"] = _recommendation_text(test_key, norm_ok, homo_ok, lang=lang)
    return out
