"""
Agrista Spatial Module — Toprak Bilimi Mekânsal Analiz
Yarıvaryogram, teorik varyogram modelleme, IDW ve Ordinary Kriging enterpolasyonu.

Literatür dayanağı: docs/01_ALT_BRANS_ISTATISTIK_LITERATUR_LOG.md (Bölüm 6)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from typing import Optional


def semivariogram(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    n_lags: int = 10,
    max_distance: Optional[float] = None,
) -> dict:
    """Deneysel yarıvaryogram hesabı.

    gamma(h) = 1/(2N(h)) * Σ (z(xi) - z(xj))² — mesafe sınıflarına göre.
    """
    x = np.asarray(x, dtype=float).flatten()
    y = np.asarray(y, dtype=float).flatten()
    values = np.asarray(values, dtype=float).flatten()

    mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(values))
    x, y, values = x[mask], y[mask], values[mask]
    n = len(x)
    if n < 10:
        raise ValueError("Yarıvaryogram için en az 10 örnekleme noktası önerilir")

    # İkili mesafeler ve yarı fark kareleri
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dist = np.sqrt(dx ** 2 + dy ** 2)
    sq_diff = (values[:, None] - values[None, :]) ** 2

    iu = np.triu_indices(n, k=1)
    distances = dist[iu]
    sq_diffs = sq_diff[iu]

    if max_distance is None:
        max_distance = float(np.max(distances) / 2)

    lag_edges = np.linspace(0, max_distance, n_lags + 1)
    lags, gammas, pair_counts = [], [], []
    for i in range(n_lags):
        mask_lag = (distances > lag_edges[i]) & (distances <= lag_edges[i + 1])
        n_pairs = int(mask_lag.sum())
        if n_pairs > 0:
            lags.append(float((lag_edges[i] + lag_edges[i + 1]) / 2))
            gammas.append(float(0.5 * np.mean(sq_diffs[mask_lag])))
            pair_counts.append(n_pairs)

    if not lags:
        raise ValueError("Hiçbir mesafe sınıfında ikili bulunamadı")

    gammas_arr = np.array(gammas)
    sill = float(np.var(values, ddof=1))
    nugget = float(gammas_arr[0])
    spatial_dependence = (sill - nugget) / sill if sill > 0 else 0.0

    return {
        "lags": lags,
        "semivariance": gammas,
        "pair_counts": pair_counts,
        "sill": sill,
        "nugget": nugget,
        "spatial_dependence_ratio": float(spatial_dependence),
        "interpretation": (
            "Güçlü mekânsal bağımlılık" if spatial_dependence > 0.75
            else "Orta mekânsal bağımlılık" if spatial_dependence > 0.25
            else "Zayıf mekânsal bağımlılık"
        ),
        "n_points": n,
    }


def idw_interpolation(
    known_x: np.ndarray,
    known_y: np.ndarray,
    known_values: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    power: float = 2.0,
) -> np.ndarray:
    """Ters mesafe ağırlıklı (IDW) enterpolasyon.

    grid_x/grid_y: 1D eksen dizileri veya eş boyutlu 2D ızgaralar.
    Döndürülen değer grid_x/grid_y ile aynı şekildedir (2D verilirse).
    """
    kx = np.asarray(known_x, dtype=float).flatten()
    ky = np.asarray(known_y, dtype=float).flatten()
    kv = np.asarray(known_values, dtype=float).flatten()
    mask = ~(np.isnan(kx) | np.isnan(ky) | np.isnan(kv))
    kx, ky, kv = kx[mask], ky[mask], kv[mask]
    if len(kv) == 0:
        raise ValueError("Bilinen örnekleme noktası yok")

    gx = np.asarray(grid_x, dtype=float)
    gy = np.asarray(grid_y, dtype=float)

    if gx.ndim == 1 and gy.ndim == 1:
        gx, gy = np.meshgrid(gx, gy)

    if gx.shape != gy.shape:
        raise ValueError("Izgara boyutları uyumsuz")

    result = np.empty(gx.shape, dtype=float)
    for i in range(gx.shape[0]):
        for j in range(gx.shape[1]):
            dist = np.sqrt((kx - gx[i, j]) ** 2 + (ky - gy[i, j]) ** 2)
            exact = dist < 1e-12
            if np.any(exact):
                result[i, j] = kv[exact][0]
                continue
            weights = 1.0 / dist ** power
            result[i, j] = np.sum(weights * kv) / np.sum(weights)

    return result


def spatial_summary(
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    n_lags: int = 10,
) -> dict:
    """Toprak örneklemesi için birleşik mekânsal özet: klasik istatistik + varyogram."""
    values = np.asarray(values, dtype=float).flatten()
    valid = values[~np.isnan(values)]
    if len(valid) < 3:
        raise ValueError("En az 3 geçerli değer gerekli")

    variogram = semivariogram(x, y, values, n_lags=n_lags)

    return {
        "n_points": int(len(valid)),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid, ddof=1)),
        "cv_pct": float(np.std(valid, ddof=1) / abs(np.mean(valid)) * 100) if np.mean(valid) != 0 else float("inf"),
        "variogram": variogram,
    }


def _variogram_eval(h: np.ndarray, model: str, nugget: float,
                    partial_sill: float, range_param: float) -> np.ndarray:
    """Teorik yarıvaryogram değeri γ(h); γ(0) = 0."""
    h = np.asarray(h, dtype=float)
    a = max(float(range_param), 1e-9)
    out = np.zeros_like(h, dtype=float)
    pos = h > 0
    hp = h[pos]
    if model == "spherical":
        r = hp / a
        vals = np.where(
            hp <= a,
            nugget + partial_sill * (1.5 * r - 0.5 * r ** 3),
            nugget + partial_sill,
        )
    elif model == "exponential":
        vals = nugget + partial_sill * (1.0 - np.exp(-3.0 * hp / a))
    elif model == "gaussian":
        vals = nugget + partial_sill * (1.0 - np.exp(-3.0 * (hp / a) ** 2))
    else:
        raise ValueError(
            f"Desteklenmeyen varyogram modeli: {model} (spherical/exponential/gaussian)"
        )
    out[pos] = vals
    return out


def fit_variogram_model(
    lags: np.ndarray | list,
    semivariance: np.ndarray | list,
    model: str = "spherical",
) -> dict:
    """Deneysel yarıvaryograma teorik model (spherical/exponential/gaussian) uydurur."""
    h = np.asarray(lags, dtype=float).flatten()
    g = np.asarray(semivariance, dtype=float).flatten()
    mask = ~(np.isnan(h) | np.isnan(g)) & (h > 0)
    h, g = h[mask], g[mask]
    if len(h) < 3:
        raise ValueError("Varyogram modeli uydurmak için en az 3 geçerli mesafe sınıfı gerekli")
    if model not in ("spherical", "exponential", "gaussian"):
        raise ValueError(
            f"Desteklenmeyen varyogram modeli: {model} (spherical/exponential/gaussian)"
        )

    def _fn(x, c0, c1, a):
        return _variogram_eval(x, model, c0, c1, a)

    c0_init = max(float(g[0]) * 0.5, 0.0)
    c1_init = max(float(np.max(g) - c0_init), 1e-6)
    a_init = max(float(np.median(h)), 1e-6)
    max_g = max(float(np.max(g)) * 3.0, 1.0)
    max_h = max(float(np.max(h)) * 3.0, 1.0)

    try:
        popt, _ = curve_fit(
            _fn,
            h,
            g,
            p0=[c0_init, c1_init, a_init],
            bounds=([0.0, 1e-9, 1e-6], [max_g, max_g, max_h]),
            maxfev=10000,
        )
        nugget, partial_sill, range_param = [float(v) for v in popt]
    except RuntimeError:
        nugget, partial_sill, range_param = c0_init, c1_init, a_init

    pred = _fn(h, nugget, partial_sill, range_param)
    ss_res = float(np.sum((g - pred) ** 2))
    ss_tot = float(np.sum((g - np.mean(g)) ** 2))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0

    return {
        "model": model,
        "nugget": nugget,
        "partial_sill": partial_sill,
        "sill": float(nugget + partial_sill),
        "range": range_param,
        "r_squared": r_squared,
        "rmse": float(np.sqrt(ss_res / len(h))),
    }


def ordinary_kriging(
    known_x: np.ndarray,
    known_y: np.ndarray,
    known_values: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    model: str = "spherical",
    variogram_params: Optional[dict] = None,
    n_lags: int = 10,
    grid: bool = True,
) -> dict:
    """Ordinary Kriging mekânsal enterpolasyonu (saf NumPy/SciPy).

    Bilinen örnekleme noktalarından yarıvaryogram modeli uydurur (veya
    verilen parametreleri kullanır) ve Lagrange çarpanlı kriging sistemiyle
    ızgara tahminleri + kriging varyansı üretir.
    """
    kx = np.asarray(known_x, dtype=float).flatten()
    ky = np.asarray(known_y, dtype=float).flatten()
    kv = np.asarray(known_values, dtype=float).flatten()
    mask = ~(np.isnan(kx) | np.isnan(ky) | np.isnan(kv))
    kx, ky, kv = kx[mask], ky[mask], kv[mask]
    n = len(kv)
    if n < 3:
        raise ValueError("Ordinary Kriging için en az 3 geçerli örnekleme noktası gerekli")

    if variogram_params is None:
        if n >= 10:
            emp = semivariogram(kx, ky, kv, n_lags=n_lags)
            vfit = fit_variogram_model(emp["lags"], emp["semivariance"], model=model)
        else:
            # Küçük örneklemde tüm ikili mesafelerden kaba başlangıç
            dx = kx[:, None] - kx[None, :]
            dy = ky[:, None] - ky[None, :]
            dmax = float(np.max(np.sqrt(dx ** 2 + dy ** 2))) or 1.0
            var_z = float(np.var(kv, ddof=1)) or 1.0
            vfit = {
                "model": model,
                "nugget": 0.0,
                "partial_sill": var_z,
                "sill": var_z,
                "range": dmax * 0.5,
                "r_squared": float("nan"),
                "rmse": float("nan"),
            }
    else:
        nugget = float(variogram_params.get("nugget", 0.0))
        partial_sill = float(
            variogram_params.get(
                "partial_sill",
                max(float(variogram_params.get("sill", 1.0)) - nugget, 1e-6),
            )
        )
        range_param = float(variogram_params.get("range", 1.0))
        vfit = {
            "model": model,
            "nugget": nugget,
            "partial_sill": partial_sill,
            "sill": nugget + partial_sill,
            "range": range_param,
            "r_squared": float("nan"),
            "rmse": float("nan"),
        }

    gx = np.asarray(grid_x, dtype=float)
    gy = np.asarray(grid_y, dtype=float)
    if grid and gx.ndim == 1 and gy.ndim == 1:
        gx, gy = np.meshgrid(gx, gy)
    if gx.shape != gy.shape:
        raise ValueError("Izgara boyutları uyumsuz")

    # Kriging katsayı matrisi A: (n + 1) × (n + 1)
    dx = kx[:, None] - kx[None, :]
    dy = ky[:, None] - ky[None, :]
    dist_mat = np.sqrt(dx ** 2 + dy ** 2)
    gamma_mat = _variogram_eval(
        dist_mat, model, vfit["nugget"], vfit["partial_sill"], vfit["range"]
    )
    np.fill_diagonal(gamma_mat, 0.0)

    A = np.ones((n + 1, n + 1), dtype=float)
    A[:n, :n] = gamma_mat
    A[n, n] = 0.0
    # Yinelenen nokta veya tekillik koruması
    jitter = 1e-10 * max(float(vfit["sill"]), 1.0)
    A[:n, :n] += np.eye(n) * jitter

    tx = gx.ravel()
    ty = gy.ravel()
    n_targets = len(tx)

    d_target = np.sqrt((kx[:, None] - tx[None, :]) ** 2 + (ky[:, None] - ty[None, :]) ** 2)
    gamma_target = _variogram_eval(
        d_target, model, vfit["nugget"], vfit["partial_sill"], vfit["range"]
    )

    B = np.ones((n + 1, n_targets), dtype=float)
    B[:n, :] = gamma_target

    try:
        sol = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(A, B, rcond=None)[0]

    weights = sol[:n, :]
    mu = sol[n, :]
    preds = weights.T @ kv
    variances = np.sum(weights * gamma_target, axis=0) + mu
    variances = np.maximum(variances, 0.0)

    # Bilinen noktalarda tam enterpolasyon (nugget=0 ise sıfır varyans)
    exact_mask = d_target < 1e-12
    if np.any(exact_mask):
        hit_targets = np.where(np.any(exact_mask, axis=0))[0]
        for j in hit_targets:
            idx = int(np.argmax(exact_mask[:, j]))
            preds[j] = kv[idx]
            variances[j] = 0.0

    return {
        "predictions": preds.reshape(gx.shape),
        "variance": variances.reshape(gx.shape),
        "mean_prediction": float(np.mean(preds)),
        "mean_variance": float(np.mean(variances)),
        "variogram_model": model,
        "variogram_params": vfit,
        "n_known": n,
    }
