"""
BW-REALESTATE-PRISM: Main Benchmark Runner & Dual-Task OP-16 Hostile Corruption Audit.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import pathlib
import time
from typing import Dict, List

import numpy as np

from realestate_data import (
    MONTHLY_END,
    MONTHLY_OOS_START,
    MONTHLY_START,
    PROP_COUNTRIES,
    QUARTERLY_END,
    QUARTERLY_OOS_START,
    QUARTERLY_START,
    REIT_VEHICLES,
    load_realestate_panels,
)
from realestate_metrics import (
    compute_reit_portfolio_series,
    evaluate_ltv_corridors,
    evaluate_property_forecasts,
    evaluate_reit_portfolio,
)
from realestate_prism_engine import (
    PROP_MODELS,
    REIT_MODELS,
    run_task_a_reit_backtest,
    run_task_b_property_backtest,
)

BASE_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def run_hostile_corruption_audit(
    panels: Dict[str, object],
    base_a: Dict[str, object],
    base_b: Dict[str, object],
    m_cutoff: str = "2015-01",
    q_cutoff: str = "2015Q1",
) -> Dict[str, object]:
    """
    Corrupt ALL monthly REIT/macro data >= m_cutoff AND ALL quarterly BIS property/macro data >= q_cutoff,
    and verify exact 0.000000e+00 drift on every pre-cutoff OOS month/quarter across BOTH tasks!
    """
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    q_dates: List[str] = panels["q_dates"]  # type: ignore[assignment]
    mc_idx = m_dates.index(m_cutoff)
    qc_idx = q_dates.index(q_cutoff)
    pre_m_oos = base_a["m_oos_dates"].index(m_cutoff)
    pre_q_oos = base_b["q_oos_dates"].index(q_cutoff)

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20261226)
    corrupted["reit_excess_ret"][mc_idx:] = rng.uniform(-0.65, 1.50, size=corrupted["reit_excess_ret"][mc_idx:].shape)
    corrupted["reit_daily_rv"][mc_idx:] = rng.uniform(0.50, 3.00, size=corrupted["reit_daily_rv"][mc_idx:].shape)
    for k in ["mort30", "dgs2", "dgs10", "baa10", "tb3", "cpi_yoy", "unrate", "houst_yoy", "permit_yoy", "cs_yoy"]:
        corrupted[k][mc_idx:] += 25.0

    corrupted["prop_idx"][qc_idx:] *= rng.uniform(0.1, 10.0, size=corrupted["prop_idx"][qc_idx:].shape)
    corrupted["prop_yoy"][qc_idx:] += 40.0
    corrupted["prop_qoq"][qc_idx:] += 15.0
    for k in ["q_mort30", "q_dgs10", "q_tb3", "q_real_mort", "q_permit_yoy"]:
        corrupted[k][qc_idx:] += 20.0

    ca = run_task_a_reit_backtest(corrupted, run_ml=True)
    cb = run_task_b_property_backtest(corrupted, run_ml=True)

    max_a = 0.0
    for m in REIT_MODELS:
        d = float(np.max(np.abs(base_a["weights"][m][:pre_m_oos] - ca["weights"][m][:pre_m_oos])))
        max_a = max(max_a, d)

    max_b = 0.0
    for h_key in ["h1q", "h4q"]:
        for m in PROP_MODELS:
            d = float(np.max(np.abs(base_b["by_h"][h_key]["preds"][m][:pre_q_oos] - cb["by_h"][h_key]["preds"][m][:pre_q_oos])))
            max_b = max(max_b, d)
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95", "gau_lo90", "gau_hi90", "gau_lo95", "gau_hi95"]:
            d = float(np.max(np.abs(base_b["by_h"][h_key][bk][:pre_q_oos] - cb["by_h"][h_key][bk][:pre_q_oos])))
            max_b = max(max_b, d)

    max_tot = max(max_a, max_b)
    return {
        "m_cutoff": m_cutoff,
        "q_cutoff": q_cutoff,
        "n_pre_m_oos": int(pre_m_oos),
        "n_pre_q_oos": int(pre_q_oos),
        "max_task_a_drift": float(max_a),
        "max_task_b_drift": float(max_b),
        "max_total_drift": float(max_tot),
        "pass": bool(max_tot == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panels = load_realestate_panels()
    res_a = run_task_a_reit_backtest(panels, run_ml=True)
    res_b = run_task_b_property_backtest(panels, run_ml=True)

    # Task A evaluation
    m_oos_dates = res_a["m_oos_dates"]
    m_oos_ex = res_a["m_oos_excess_ret"]
    prism_net10, _ = compute_reit_portfolio_series(res_a["weights"]["BW_REALESTATE_PRISM"], m_oos_ex, tc_bps=10.0)

    task_a_res: Dict[str, Dict[str, object]] = {}
    net10_dict: Dict[str, np.ndarray] = {}
    net25_dict: Dict[str, np.ndarray] = {}
    for m in REIT_MODELS:
        w = res_a["weights"][m]
        r10, _ = compute_reit_portfolio_series(w, m_oos_ex, tc_bps=10.0)
        r25, _ = compute_reit_portfolio_series(w, m_oos_ex, tc_bps=25.0)
        net10_dict[m] = r10
        net25_dict[m] = r25
        ref = None if m == "BW_REALESTATE_PRISM" else prism_net10
        task_a_res[m] = evaluate_reit_portfolio(w, m_oos_ex, m_oos_dates, ref_net10=ref)

    # Task B evaluation
    task_b_forecasts: Dict[str, Dict[str, object]] = {}
    task_b_corridors: Dict[str, Dict[str, object]] = {}
    for h in [1, 4]:
        h_key = f"h{h}q"
        hb = res_b["by_h"][h_key]
        y_t = hb["y_true"]
        y_rw = hb["preds"]["Random_Walk_Prop"]
        task_b_forecasts[h_key] = {
            m: evaluate_property_forecasts(y_t, hb["preds"][m], y_rw, PROP_COUNTRIES, horizon_q=h)
            for m in PROP_MODELS
        }
        task_b_corridors[h_key] = {
            "aci_90": evaluate_ltv_corridors(y_t, hb["aci_lo90"], hb["aci_hi90"], 0.10, PROP_COUNTRIES),
            "gauss_90": evaluate_ltv_corridors(y_t, hb["gau_lo90"], hb["gau_hi90"], 0.10, PROP_COUNTRIES),
            "aci_95": evaluate_ltv_corridors(y_t, hb["aci_lo95"], hb["aci_hi95"], 0.05, PROP_COUNTRIES),
            "gauss_95": evaluate_ltv_corridors(y_t, hb["gau_lo95"], hb["gau_hi95"], 0.05, PROP_COUNTRIES),
        }

    # Pooled 2-horizon summary for Task B
    task_b_pooled: Dict[str, Dict[str, float]] = {}
    for m in PROP_MODELS:
        r1 = task_b_forecasts["h1q"][m]
        r4 = task_b_forecasts["h4q"][m]
        task_b_pooled[m] = {
            "mean_2h_rmse_pp": float(0.5 * (r1["mean_rmse_pp"] + r4["mean_rmse_pp"])),
            "mean_2h_rel_rw": float(0.5 * (r1["rel_rw"] + r4["rel_rw"])),
            "mean_2h_uk_rmse_pp": float(0.5 * (r1["uk_rmse_pp"] + r4["uk_rmse_pp"])),
        }

    audit_2015 = run_hostile_corruption_audit(panels, res_a, res_b, m_cutoff="2015-01", q_cutoff="2015Q1")
    elapsed = time.perf_counter() - t0

    summary = {
        "benchmark_name": "BW-REALESTATE-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": 26,
        "reit_vehicles": REIT_VEHICLES,
        "prop_countries": PROP_COUNTRIES,
        "monthly_sample": f"{MONTHLY_START}..{MONTHLY_END}",
        "monthly_oos": f"{MONTHLY_OOS_START}..{MONTHLY_END}",
        "n_m_oos": len(m_oos_dates),
        "quarterly_sample": f"{QUARTERLY_START}..{QUARTERLY_END}",
        "quarterly_oos": f"{QUARTERLY_OOS_START}..{QUARTERLY_END}",
        "n_q_oos": len(res_b["q_oos_dates"]),
        "reit_diagnostics": panels["reit_diagnostics"],
        "task_a_reit_results": task_a_res,
        "task_b_property_pooled": task_b_pooled,
        "task_b_property_forecasts": task_b_forecasts,
        "task_b_ltv_corridors": task_b_corridors,
        "op16_hostile_audit_2015": audit_2015,
        "runtime_sec": round(elapsed, 2),
    }

    (RESULTS_DIR / "bw_realestate_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    npz_payload = {
        "m_oos_dates": np.array(m_oos_dates),
        "reit_vehicles": np.array(REIT_VEHICLES),
        "m_oos_excess_ret": m_oos_ex,
        "stress_trace": res_a["stress_trace"],
        "q_oos_dates": np.array(res_b["q_oos_dates"]),
        "prop_countries": np.array(PROP_COUNTRIES),
    }
    for m in REIT_MODELS:
        npz_payload[f"W_{m}"] = res_a["weights"][m]
        npz_payload[f"net10_{m}"] = net10_dict[m]
        npz_payload[f"net25_{m}"] = net25_dict[m]
    for h_key in ["h1q", "h4q"]:
        hb = res_b["by_h"][h_key]
        npz_payload[f"{h_key}_y_true"] = hb["y_true"]
        for m in PROP_MODELS:
            npz_payload[f"{h_key}_pred_{m}"] = hb["preds"][m]
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95", "gau_lo90", "gau_hi90", "gau_lo95", "gau_hi95"]:
            npz_payload[f"{h_key}_{bk}"] = hb[bk]

    np.savez_compressed(RESULTS_DIR / "realestate_oos.npz", **npz_payload)

    print(f"\n[BW-REALESTATE-PRISM] Completed in {elapsed:.1f}s")
    print(f"OP-16 Hostile Audit (>=2015-01 / >=2015Q1): max_drift={audit_2015['max_total_drift']:.6e} PASS={audit_2015['pass']}\n")
    print("=== TASK A: Multi-Vehicle Public REIT Macro-Rate Allocation (2004-2025, 264 OOS mos) ===")
    print(f"{'Model (sum|w_i|<=1.0)':23s} | {'SR10':>6s} | {'SR25':>6s} | {'Sort':>5s} | {'MaxDD':>7s} | {'Calm':>5s} | {'TO/yr':>6s} | {'08GFC':>6s} | {'20Cov':>6s} | {'22CRE':>6s} | {'JK p':>7s}")
    print("-" * 116)
    for m in sorted(REIT_MODELS, key=lambda x: task_a_res[x]["net_sharpe_10bp"], reverse=True):
        r = task_a_res[m]
        c = r["crises"]
        print(
            f"{m:23s} | {r['net_sharpe_10bp']:+6.3f} | {r['net_sharpe_25bp']:+6.3f} | {r['sortino_10bp']:+5.2f} | "
            f"{r['max_dd_10bp_pct']:+6.1f}% | {r['calmar_10bp']:5.2f} | {r['ann_turnover_pct']:5.0f}% | "
            f"{c['housing_gfc_2008']['cum_ret_pct']:+5.1f}% | {c['covid_2020']['cum_ret_pct']:+5.1f}% | "
            f"{c['cre_rate_shock_2022_24']['cum_ret_pct']:+5.1f}% | {r['jk_p_vs_prism']:7.4f}"
        )

    print("\n=== TASK B: 7-Country BIS Real Property-Price Forecasting (1995Q1-2025Q4, 124 OOS qtrs x 7) ===")
    print(f"{'Model':23s} | {'h=1Q G7':>7s} | {'h=1Q UK':>7s} | {'DM1 p':>9s} | {'h=4Q G7':>7s} | {'h=4Q UK':>7s} | {'DM4 p':>9s} | {'2H Mean':>7s}")
    print("-" * 98)
    for m in sorted(PROP_MODELS, key=lambda x: task_b_pooled[x]["mean_2h_rmse_pp"]):
        r1 = task_b_forecasts["h1q"][m]
        r4 = task_b_forecasts["h4q"][m]
        print(
            f"{m:23s} | {r1['mean_rmse_pp']:7.3f} | {r1['uk_rmse_pp']:7.3f} | {r1['dm_p_vs_rw']:9.2e} | "
            f"{r4['mean_rmse_pp']:7.3f} | {r4['uk_rmse_pp']:7.3f} | {r4['dm_p_vs_rw']:9.2e} | "
            f"{task_b_pooled[m]['mean_2h_rmse_pp']:7.3f}"
        )

    print("\n=== TASK B: Lender LTV Adaptive Conformal Stress Corridors (90% & 95%) ===")
    for h_key in ["h1q", "h4q"]:
        cb = task_b_corridors[h_key]
        print(
            f"  {h_key} 90%: ACI Cov={cb['aci_90']['coverage_pct']:.2f}% (UK {cb['aci_90']['uk_coverage_pct']:.2f}%) W={cb['aci_90']['winkler_pp']:.2f} pp "
            f"vs Gauss {cb['gauss_90']['coverage_pct']:.2f}% W={cb['gauss_90']['winkler_pp']:.2f} pp"
        )
        print(
            f"  {h_key} 95%: ACI Cov={cb['aci_95']['coverage_pct']:.2f}% (UK {cb['aci_95']['uk_coverage_pct']:.2f}%) W={cb['aci_95']['winkler_pp']:.2f} pp "
            f"vs Gauss {cb['gauss_95']['coverage_pct']:.2f}% W={cb['gauss_95']['winkler_pp']:.2f} pp"
        )


if __name__ == "__main__":
    main()
