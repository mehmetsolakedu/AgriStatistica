"""
Agrista Economics Module — Tarım Ekonomisi
Etkinlik analizi (DEA, SFA) ve teknoloji benimseme (logit/probit) modelleri.

Literatür dayanağı: docs/01_ALT_BRANS_ISTATISTIK_LITERATUR_LOG.md (Bölüm 7)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import linprog, minimize
from scipy.special import log_ndtr


def dea_efficiency(
    inputs: pd.DataFrame,
    outputs: pd.DataFrame,
    model: str = "CCR",
    orientation: str = "input",
) -> dict:
    """Veri Zarflama Analizi (DEA) — CCR veya BCC, girdi yönelimli.

    inputs: DMU × girdiler matrisi (index = işletme/DMU adı)
    outputs: DMU × çıktılar matrisi (aynı index)
    Doğrusal programlama (scipy.optimize.linprog) ile çözülür.
    """
    if not inputs.index.equals(outputs.index):
        raise ValueError("Girdi ve çıktı tablolarının indexleri aynı olmalı")
    if orientation != "input":
        raise ValueError("Şu an yalnızca girdi yönelimli (input) DEA destekleniyor")

    X = inputs.to_numpy(dtype=float)
    Y = outputs.to_numpy(dtype=float)
    n, m = X.shape
    s = Y.shape[1]
    if n < 2 or m < 1 or s < 1:
        raise ValueError("DEA için en az 2 DMU, 1 girdi ve 1 çıktı gerekli")

    names = [str(i) for i in inputs.index]
    efficiencies = {}

    for o in range(n):
        # Değişkenler: [theta, lambda_1..lambda_n]
        c = np.zeros(n + 1)
        c[0] = 1.0  # minimize theta

        # Girdi kısıtları: Σ λ_j x_ij ≤ θ x_io  →  Σ λ_j x_ij - θ x_io ≤ 0
        A_in = np.zeros((m, n + 1))
        A_in[:, 1:] = X.T
        A_in[:, 0] = -X[o]
        b_in = np.zeros(m)

        # Çıktı kısıtları: Σ λ_j y_rj ≥ y_ro  →  -Σ λ_j y_rj ≤ -y_ro
        A_out = np.zeros((s, n + 1))
        A_out[:, 1:] = -Y.T
        b_out = -Y[o]

        A_ub = np.vstack([A_in, A_out])
        b_ub = np.concatenate([b_in, b_out])

        bounds = [(None, None)] + [(0, None)] * n

        # BCC: Σ λ = 1
        A_eq, b_eq = None, None
        if model == "BCC":
            A_eq = np.zeros((1, n + 1))
            A_eq[0, 1:] = 1.0
            b_eq = [1.0]
        elif model != "CCR":
            raise ValueError(f"Desteklenmeyen DEA modeli: {model}")

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                      bounds=bounds, method="highs")
        if res.status != 0:
            raise ValueError(f"DMU '{names[o]}' için LP çözülemedi: {res.message}")
        efficiencies[names[o]] = float(min(max(res.x[0], 0.0), 1.0 + 1e-9))

    eff_array = np.array(list(efficiencies.values()))
    efficient_dmus = [name for name, e in efficiencies.items() if e >= 0.999]

    return {
        "model": model,
        "orientation": orientation,
        "efficiencies": efficiencies,
        "mean_efficiency": float(np.mean(eff_array)),
        "efficient_dmus": efficient_dmus,
        "n_dmu": n,
        "n_inputs": m,
        "n_outputs": s,
    }


def adoption_logit(
    data: pd.DataFrame,
    dependent_col: str,
    predictors: list,
    link: str = "logit",
) -> dict:
    """Teknoloji benimseme modeli — ikili yanıt (0/1) için Logit veya Probit.

    Katsayılar, olabilirlik oranı testi ve odds oranları döndürülür.
    """
    cols = [dependent_col] + list(predictors)
    valid = data[cols].dropna()
    if len(valid) < len(predictors) + 5:
        raise ValueError("İkili yanıt modeli için yeterli veri yok")
    if not valid[dependent_col].isin([0, 1]).all():
        raise ValueError("Bağımlı değişken yalnızca 0/1 değerleri almalı")
    if valid[dependent_col].nunique() < 2:
        raise ValueError("Bağımlı değişkende her iki sonuç da gözlenmeli")

    y = valid[dependent_col].astype(float)
    X = sm.add_constant(valid[predictors].astype(float))

    model_cls = sm.Logit if link == "logit" else sm.Probit if link == "probit" else None
    if model_cls is None:
        raise ValueError(f"Desteklenmeyen bağlantı: {link} (logit/probit)")

    model = model_cls(y, X).fit(disp=0)

    odds_ratios = {
        k_: float(np.exp(v)) for k_, v in model.params.items() if k_ != "const"
    } if link == "logit" else {}

    # Sınıflandırma başarısı (0.5 eşik)
    predicted = (model.predict(X) >= 0.5).astype(int)
    accuracy = float((predicted == y.to_numpy()).mean())

    return {
        "model": link,
        "pseudo_r_squared": float(model.prsquared),
        "llf": float(model.llf),
        "aic": float(model.aic),
        "coefficients": {k_: float(v) for k_, v in model.params.items()},
        "p_values": {k_: float(v) for k_, v in model.pvalues.items()},
        "odds_ratios": odds_ratios,
        "significant_predictors": [k_ for k_, v in model.pvalues.items() if v < 0.05 and k_ != "const"],
        "classification_accuracy": accuracy,
        "n_obs": int(len(valid)),
        "adoption_rate": float(y.mean()),
    }


def partial_budget(
    added_revenue: float,
    reduced_costs: float,
    added_costs: float,
    reduced_revenue: float = 0.0,
) -> dict:
    """Kısmi bütçe analizi — teknoloji değişikliğinin net kârlılığı."""
    total_benefits = added_revenue + reduced_costs
    total_costs = added_costs + reduced_revenue
    net_change = total_benefits - total_costs

    return {
        "total_benefits": float(total_benefits),
        "total_costs": float(total_costs),
        "net_change": float(net_change),
        "profitable": bool(net_change > 0),
        "benefit_cost_ratio": float(total_benefits / total_costs) if total_costs > 0 else float("inf"),
    }


def stochastic_frontier(
    data: pd.DataFrame,
    output_col: str,
    input_cols: list,
    log_transform: bool = True,
) -> dict:
    """Stokastik Sınır Analizi (SFA — Aigner, Lovell & Schmidt 1977, yarı-normal).

    Üretim sınırı: y_i = β_0 + X_i β + v_i - u_i
      v_i ~ N(0, σ_v²),  u_i ~ |N(0, σ_u²)|
    log_transform=True iken Cobb-Douglas formu (ln y ~ ln X) tahmin edilir.
    Teknik etkinlik Battese & Coelli (1988) koşullu beklentisi ile hesaplanır.
    """
    input_cols = list(input_cols)
    if not input_cols:
        raise ValueError("SFA için en az 1 girdi sütunu gerekli")
    cols = [output_col] + input_cols
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise ValueError(f"Sütunlar bulunamadı: {missing}")

    valid = data[cols].dropna().astype(float)
    n = len(valid)
    k = len(input_cols)
    if n < k + 5:
        raise ValueError("SFA tahmini için yeterli gözlem yok")

    if log_transform:
        if (valid <= 0).any().any():
            raise ValueError("Log dönüşümü (Cobb-Douglas) için tüm çıktı ve girdiler pozitif olmalı")
        y = np.log(valid[output_col].to_numpy(dtype=float))
        X_raw = np.log(valid[input_cols].to_numpy(dtype=float))
    else:
        y = valid[output_col].to_numpy(dtype=float)
        X_raw = valid[input_cols].to_numpy(dtype=float)

    X = np.column_stack([np.ones(n), X_raw])
    param_names = ["const"] + [f"ln_{c}" if log_transform else c for c in input_cols]

    # OLS başlangıç tahmini ve referans log-olabilirlik
    ols_res = sm.OLS(y, X).fit()
    beta_ols = ols_res.params.astype(float)
    resid = y - X @ beta_ols
    m2 = float(np.mean(resid ** 2))
    m3 = float(np.mean(resid ** 3))
    llf_ols = float(ols_res.llf)

    # Negatif log-olabilirlik: theta = [beta_0..beta_k, log_sigma_v, log_sigma_u]
    p_dim = k + 1

    def _nll(theta):
        beta = theta[:p_dim]
        log_sv = np.clip(theta[p_dim], -12.0, 12.0)
        log_su = np.clip(theta[p_dim + 1], -12.0, 12.0)
        sv = np.exp(log_sv)
        su = np.exp(log_su)
        sigma = np.hypot(sv, su)
        lam = su / sv
        eps = y - X @ beta
        ll = (
            -n * np.log(sigma)
            + 0.5 * n * np.log(2.0 / np.pi)
            - 0.5 * np.sum((eps / sigma) ** 2)
            + np.sum(log_ndtr(-eps * lam / sigma))
        )
        if not np.isfinite(ll):
            return 1e12
        return float(-ll)

    # Çoklu başlangıç noktası (momentler yöntemi + ızgara)
    starts = []
    c_skew = np.sqrt(2.0 / np.pi) * (4.0 / np.pi - 1.0)
    if m3 < 0:
        su0 = float(((-m3) / c_skew) ** (1.0 / 3.0))
        sv2 = max(m2 - (1.0 - 2.0 / np.pi) * su0 ** 2, 0.05 * max(m2, 1e-6))
        sv0 = float(np.sqrt(sv2))
        b0 = beta_ols.copy()
        b0[0] += su0 * np.sqrt(2.0 / np.pi)
        starts.append(np.concatenate([b0, [np.log(max(sv0, 1e-4)), np.log(max(su0, 1e-4))]]))

    s_base = float(np.sqrt(max(m2, 1e-6)))
    for lam0 in (0.5, 1.5, 3.0):
        sv0 = s_base / np.hypot(1.0, lam0)
        su0 = sv0 * lam0
        b0 = beta_ols.copy()
        b0[0] += su0 * np.sqrt(2.0 / np.pi)
        starts.append(np.concatenate([b0, [np.log(max(sv0, 1e-4)), np.log(max(su0, 1e-4))]]))

    best = None
    for x0 in starts:
        res = minimize(_nll, x0, method="BFGS", options={"maxiter": 500})
        if best is None or res.fun < best.fun:
            best = res

    theta_hat = best.x
    beta_hat = theta_hat[:p_dim]
    sigma_v = float(np.exp(np.clip(theta_hat[p_dim], -12.0, 12.0)))
    sigma_u = float(np.exp(np.clip(theta_hat[p_dim + 1], -12.0, 12.0)))
    sigma = float(np.hypot(sigma_v, sigma_u))
    lam = float(sigma_u / sigma_v) if sigma_v > 0 else float("inf")
    gamma = float((sigma_u ** 2) / (sigma ** 2)) if sigma > 0 else 0.0
    llf = float(-best.fun)
    aic = float(2 * len(theta_hat) - 2 * llf)

    # Yaklaşık standart hatalar (ters Hessian köşegeni)
    hess_inv = getattr(best, "hess_inv", None)
    if hess_inv is not None and np.all(np.isfinite(hess_inv)):
        diag = np.diag(hess_inv)[:p_dim]
        se = np.where(diag > 0, np.sqrt(diag), np.nan)
    else:
        se = np.full(p_dim, np.nan)

    p_values = {}
    std_errors = {}
    for idx, name in enumerate(param_names):
        s_i = float(se[idx]) if np.isfinite(se[idx]) else float("nan")
        std_errors[name] = s_i
        if np.isfinite(s_i) and s_i > 0:
            z = abs(beta_hat[idx] / s_i)
            p_values[name] = float(2.0 * stats.norm.sf(z))
        else:
            p_values[name] = float("nan")

    # Battese & Coelli (1988) firma düzeyi teknik etkinlik: E[exp(-u_i) | eps_i]
    eps = y - X @ beta_hat
    mu_star = -eps * (sigma_u ** 2) / (sigma ** 2)
    sigma_star = (sigma_u * sigma_v) / sigma
    if sigma_star > 1e-12:
        ratio = mu_star / sigma_star
        log_te = (
            log_ndtr(ratio - sigma_star)
            - log_ndtr(ratio)
            - mu_star
            + 0.5 * (sigma_star ** 2)
        )
        te = np.clip(np.exp(np.clip(log_te, -50.0, 0.0)), 0.0, 1.0)
    else:
        te = np.ones(n, dtype=float)

    # Tek yönlü etkinsizlik LR testi (Kodde-Palm karma ki-kare: 0.5*chi2(0) + 0.5*chi2(1))
    lr_stat = float(max(2.0 * (llf - llf_ols), 0.0))
    lr_p = float(0.5 * stats.chi2.sf(lr_stat, df=1)) if lr_stat > 0 else 1.0

    efficiencies = {str(idx): float(val) for idx, val in zip(valid.index, te)}
    return {
        "model": "SFA (Half-Normal)",
        "log_transform": bool(log_transform),
        "coefficients": {name: float(val) for name, val in zip(param_names, beta_hat)},
        "std_errors": std_errors,
        "p_values": p_values,
        "sigma_v": sigma_v,
        "sigma_u": sigma_u,
        "sigma": sigma,
        "lambda_ratio": lam,
        "gamma": gamma,
        "log_likelihood": llf,
        "ols_log_likelihood": llf_ols,
        "aic": aic,
        "lr_test_inefficiency": {
            "statistic": lr_stat,
            "p_value": lr_p,
            "significant_at_005": bool(lr_p < 0.05),
        },
        "efficiencies": efficiencies,
        "mean_efficiency": float(np.mean(te)),
        "min_efficiency": float(np.min(te)),
        "max_efficiency": float(np.max(te)),
        "n_obs": int(n),
        "converged": bool(best.success),
    }
