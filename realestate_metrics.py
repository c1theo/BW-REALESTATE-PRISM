"""
BW-REALESTATE-PRISM: Institutional REIT Portfolio Metrics, Property-Crisis Attribution,
G7+UK Housing Forecast Accuracy (DM HAC), and Lender LTV Conformal Stress Corridor Metrics.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

REIT_CRISES: Dict[str, Tuple[str, str]] = {
    "housing_gfc_2008": ("2007-02", "2009-02"),
    "covid_2020": ("2020-02", "2020-03"),
    "cre_rate_shock_2022_24": ("2022-01", "2023-10"),
}


def compute_reit_portfolio_series(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    T, N = weights.shape
    tc = tc_bps / 10000.0
    net_ret = np.zeros(T, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    w_prev_drifted = np.zeros(N, dtype=np.float64)

    for t in range(T):
        w_t = weights[t]
        gross_lev = float(np.sum(np.abs(w_t)))
        if gross_lev > 1.0 + 1e-8:
            raise ValueError(f"Gross cap violated at t={t}: {gross_lev:.6f} > 1.0")
        to_t = float(np.sum(np.abs(w_t - w_prev_drifted)))
        gross_r = float(np.dot(w_t, excess_ret[t]))
        net_ret[t] = gross_r - tc * to_t
        turnover[t] = to_t

        denom = max(1.0 + gross_r, 0.25)
        w_prev_drifted = (w_t * (1.0 + excess_ret[t])) / denom

    return net_ret, turnover


def max_drawdown(ret: np.ndarray) -> float:
    w = np.cumprod(1.0 + ret)
    pk = np.maximum.accumulate(np.concatenate(([1.0], w)))[1:]
    return float(np.min(w / pk - 1.0))


def jobson_korkie_memmel_pvalue(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[float, float]:
    T = len(r_a)
    mu_a, mu_b = float(np.mean(r_a)), float(np.mean(r_b))
    s_a, s_b = float(np.std(r_a, ddof=1)), float(np.std(r_b, ddof=1))
    if s_a < 1e-12 or s_b < 1e-12:
        return 0.0, 1.0
    sr_a, sr_b = mu_a / s_a, mu_b / s_b
    rho = float(np.clip(np.corrcoef(r_a, r_b)[0, 1], -0.9999, 0.9999))
    theta = (1.0 / T) * (
        2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2))
    )
    if theta <= 1e-15:
        return 0.0, 1.0
    z = (sr_a - sr_b) / np.sqrt(theta)
    return float(z), float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


def evaluate_reit_portfolio(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    dates: List[str],
    ref_net10: np.ndarray | None = None,
) -> Dict[str, object]:
    r0, _ = compute_reit_portfolio_series(weights, excess_ret, tc_bps=0.0)
    r10, to = compute_reit_portfolio_series(weights, excess_ret, tc_bps=10.0)
    r25, _ = compute_reit_portfolio_series(weights, excess_ret, tc_bps=25.0)

    def _sr(r: np.ndarray) -> float:
        s = float(np.std(r, ddof=1))
        return float((np.mean(r) / s) * np.sqrt(12.0)) if s > 1e-12 else 0.0

    def _sortino(r: np.ndarray) -> float:
        ds = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
        return float((np.mean(r) / ds) * np.sqrt(12.0)) if ds > 1e-12 else 0.0

    ann_ret10 = float(np.mean(r10) * 12.0)
    ann_vol10 = float(np.std(r10, ddof=1) * np.sqrt(12.0))
    cer10 = float((np.mean(r10) - 0.5 * 3.0 * np.var(r10, ddof=1)) * 12.0)
    mdd10 = max_drawdown(r10)
    wealth10 = float(np.prod(1.0 + r10))
    ann_to = float(np.mean(to) * 12.0)

    crises: Dict[str, Dict[str, float]] = {}
    for cname, (d0, d1) in REIT_CRISES.items():
        idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
        sub = r10[idx]
        crises[cname] = {
            "cum_ret_pct": round(100.0 * float(np.prod(1.0 + sub) - 1.0), 2),
            "max_dd_pct": round(100.0 * max_drawdown(sub), 2),
        }

    jk_z, jk_p = (0.0, 1.0) if ref_net10 is None else jobson_korkie_memmel_pvalue(ref_net10, r10)

    return {
        "gross_sharpe": float(_sr(r0)),
        "net_sharpe_10bp": float(_sr(r10)),
        "net_sharpe_25bp": float(_sr(r25)),
        "sortino_10bp": float(_sortino(r10)),
        "ann_ret_10bp_pct": float(100.0 * ann_ret10),
        "ann_vol_10bp_pct": float(100.0 * ann_vol10),
        "cer_10bp_pct": float(100.0 * cer10),
        "max_dd_10bp_pct": float(100.0 * mdd10),
        "calmar_10bp": float(ann_ret10 / abs(mdd10)) if abs(mdd10) > 1e-8 else 0.0,
        "final_wealth_10bp": float(wealth10),
        "ann_turnover_pct": float(100.0 * ann_to),
        "mean_gross_lev": float(np.mean(np.sum(np.abs(weights), axis=1))),
        "max_gross_lev": float(np.max(np.sum(np.abs(weights), axis=1))),
        "jk_z_vs_prism": float(jk_z),
        "jk_p_vs_prism": float(jk_p),
        "crises": crises,
    }


def diebold_mariano_hac(e_bench: np.ndarray, e_model: np.ndarray, lag: int = 1) -> Tuple[float, float]:
    """
    Two-sided Diebold-Mariano (1995) test with Newey-West HAC variance on
    cross-country mean quarterly squared error differential d_q = MSE_bench(q) - MSE_model(q).
    Positive DM stat means `model` beats `bench`.
    """
    d = np.mean(e_bench ** 2, axis=1) - np.mean(e_model ** 2, axis=1)
    T = len(d)
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.mean(dc * dc))
    var_hac = gamma0
    for l in range(1, max(lag, 1) + 1):
        w = 1.0 - l / (max(lag, 1) + 1.0)
        g_l = float(np.mean(dc[l:] * dc[:-l]))
        var_hac += 2.0 * w * g_l
    se = np.sqrt(max(var_hac, 1e-12) / T)
    dm = d_bar / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(dm))))
    return float(dm), p


def evaluate_property_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_rw: np.ndarray,
    countries: List[str],
    horizon_q: int,
) -> Dict[str, object]:
    err = y_true - y_pred
    err_rw = y_true - y_rw
    per_c = [float(np.sqrt(np.mean(err[:, j] ** 2))) for j in range(len(countries))]
    per_c_rw = [float(np.sqrt(np.mean(err_rw[:, j] ** 2))) for j in range(len(countries))]
    mean_rmse = float(np.mean(per_c))
    mean_rw = float(np.mean(per_c_rw))
    uk_idx = countries.index("UK")
    dm_stat, dm_p = diebold_mariano_hac(err_rw, err, lag=horizon_q)
    return {
        "mean_rmse_pp": mean_rmse,
        "rel_rw": float(mean_rmse / max(mean_rw, 1e-9)),
        "mae_pp": float(np.mean(np.abs(err))),
        "uk_rmse_pp": per_c[uk_idx],
        "uk_rel_rw": float(per_c[uk_idx] / max(per_c_rw[uk_idx], 1e-9)),
        "dm_stat_vs_rw": dm_stat,
        "dm_p_vs_rw": dm_p,
        "per_country_rmse_pp": {countries[j]: round(per_c[j], 4) for j in range(len(countries))},
    }


def evaluate_ltv_corridors(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float,
    countries: List[str],
) -> Dict[str, object]:
    cov = (y_true >= lo) & (y_true <= hi)
    width = hi - lo
    winkler = width + (2.0 / alpha) * (np.maximum(lo - y_true, 0.0) + np.maximum(y_true - hi, 0.0))
    cov_pct = float(100.0 * np.mean(cov))
    nom_pct = float(100.0 * (1.0 - alpha))
    uk_idx = countries.index("UK")
    return {
        "nominal_pct": nom_pct,
        "coverage_pct": cov_pct,
        "uk_coverage_pct": float(100.0 * np.mean(cov[:, uk_idx])),
        "coverage_err_pp": float(abs(cov_pct - nom_pct)),
        "winkler_pp": float(np.mean(winkler)),
        "uk_winkler_pp": float(np.mean(winkler[:, uk_idx])),
        "mean_width_pp": float(np.mean(width)),
    }
