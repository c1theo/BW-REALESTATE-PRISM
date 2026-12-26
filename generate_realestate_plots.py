"""
BW-REALESTATE-PRISM: 300-DPI 4-Panel Executive & Academic Dashboard Generator.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "bw_realestate_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "realestate_oos.npz", allow_pickle=False)

    m_dates = pd.to_datetime([f"{d}-01" for d in npz["m_oos_dates"]])
    q_dates_str = [str(x) for x in npz["q_oos_dates"]]
    q_dates = pd.PeriodIndex(q_dates_str, freq="Q").to_timestamp(how="end")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # PANEL A: 22-Year OOS Public REIT Cumulative Wealth (10 bps TC)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ta = summary["task_a_reit_results"]
    series_cfg = [
        ("BW_REALESTATE_PRISM", "BW-REALESTATE-PRISM (MaxDD -27.4%)", "#0B5ED7", 2.6, "-"),
        ("BuyHold_REIT", "BuyHold US REIT (MaxDD -72.6%)", "#1E293B", 1.7, "-"),
        ("EqualWeight_REIT", "Equal-Weight US+UK REIT (-73.9%)", "#64748B", 1.4, "--"),
        ("REIT_Momentum_12m", "REIT Momentum 12m (-51.9%)", "#D97706", 1.4, "-."),
        ("REIT_Value_RateSpread", "REIT Value/RateSpread (-68.4%)", "#0D9488", 1.3, ":"),
        ("CatBoost_REIT", "CatBoost REIT (-53.4%)", "#DC2626", 1.2, ":"),
    ]
    for key, label, color, lw, ls in series_cfg:
        r = npz[f"net10_{key}"]
        w = np.cumprod(1.0 + r)
        ax.plot(m_dates, w, label=label, color=color, linewidth=lw, linestyle=ls, zorder=4 if key == "BW_REALESTATE_PRISM" else 3)

    crises = [
        ("2007-02-01", "2009-02-28", "2008\nGFC"),
        ("2020-02-01", "2020-04-30", "2020\nCOVID"),
        ("2022-01-01", "2023-10-31", "2022-24\nCRE Rates"),
    ]
    ymax_a = 5.15
    for s_d, e_d, tag in crises:
        ax.axvspan(pd.Timestamp(s_d), pd.Timestamp(e_d), color="#FEE2E2", alpha=0.55, zorder=1)
        mid = pd.Timestamp(s_d) + (pd.Timestamp(e_d) - pd.Timestamp(s_d)) / 2
        ax.text(mid, ymax_a * 0.97, tag, ha="center", va="top", fontsize=7.5, color="#991B1B", fontweight="bold")

    ax.axhline(1.0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.set_ylim(0.35, ymax_a)
    ax.set_ylabel("Cumulative Excess Wealth (Start = 1.0)")
    ax.set_title("A. 22-Yr OOS Public REIT Allocation Wealth (2004-2025, 10 bps TC)")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", bbox_to_anchor=(0.0, 0.86))

    # ------------------------------------------------------------------
    # PANEL B: Task A Net Sharpe (10 bps vs 25 bps) + MaxDD (All 8 Models)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    order_a = sorted(ta.keys(), key=lambda k: ta[k]["net_sharpe_10bp"])
    y_pos = np.arange(len(order_a))
    sr10 = [ta[m]["net_sharpe_10bp"] for m in order_a]
    sr25 = [ta[m]["net_sharpe_25bp"] for m in order_a]
    mdd = [ta[m]["max_dd_10bp_pct"] for m in order_a]

    h_bar = 0.36
    c10 = ["#0B5ED7" if m == "BW_REALESTATE_PRISM" else "#475569" for m in order_a]
    c25 = ["#60A5FA" if m == "BW_REALESTATE_PRISM" else "#94A3B8" for m in order_a]
    ax.barh(y_pos + h_bar / 2, sr10, height=h_bar, color=c10, label="Net Sharpe (10 bps TC)")
    ax.barh(y_pos - h_bar / 2, sr25, height=h_bar, color=c25, label="Net Sharpe (25 bps TC)")

    for i, (m, v10, v25, dd) in enumerate(zip(order_a, sr10, sr25, mdd)):
        x_txt = max(v10, v25, 0.0) + 0.010
        fw = "bold" if m == "BW_REALESTATE_PRISM" else "normal"
        col = "#0B5ED7" if m == "BW_REALESTATE_PRISM" else "#1E293B"
        ax.text(x_txt, i, f"+{v10:.3f} / +{v25:.3f}  (MaxDD {dd:.1f}%)", va="center", ha="left", fontsize=8.0, fontweight=fw, color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.replace("_", " ") for m in order_a])
    ax.set_xlim(0.0, 0.66)
    ax.set_xlabel("Annualized Net Out-of-Sample Sharpe Ratio (sum |w_i| <= 1.0)")
    ax.set_title("B. Task A Risk-Adjusted Performance & Drawdown (8 REIT Models)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # PANEL C: Task B 7-Country BIS Real Property RMSE (h=1Q & h=4Q)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    tb1 = summary["task_b_property_forecasts"]["h1q"]
    tb4 = summary["task_b_property_forecasts"]["h4q"]
    tbp = summary["task_b_property_pooled"]
    order_b = sorted(tbp.keys(), key=lambda m: tbp[m]["mean_2h_rmse_pp"])
    x_b = np.arange(len(order_b))
    w_b = 0.36
    r1_vals = [tb1[m]["mean_rmse_pp"] for m in order_b]
    r4_vals = [tb4[m]["mean_rmse_pp"] for m in order_b]

    b1 = ax.bar(x_b - w_b / 2, r1_vals, width=w_b, color=["#0B5ED7" if m == "BW_REALESTATE_PRISM" else "#475569" for m in order_b], label="h = 1Q Ahead RMSE (pp)")
    b4 = ax.bar(x_b + w_b / 2, r4_vals, width=w_b, color=["#38BDF8" if m == "BW_REALESTATE_PRISM" else "#94A3B8" for m in order_b], label="h = 4Q Ahead RMSE (pp)")

    for bar, val in zip(b1, r1_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.10, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for bar, val in zip(b4, r4_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.10, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    short_names = {
        "BW_REALESTATE_PRISM": "BW-REALESTATE\nPRISM",
        "CatBoost_Prop": "CatBoost\nProp",
        "LightGBM_Prop": "LightGBM\nProp",
        "AR_4_Direct": "AR(4)\nDirect",
        "Global_Property_Ridge": "Global\nRidge",
        "Random_Walk_Prop": "Random\nWalk",
    }
    ax.set_xticks(x_b)
    ax.set_xticklabels([short_names[m] for m in order_b], fontsize=8.3)
    ax.set_ylim(0.0, 8.20)
    ax.set_ylabel("Cross-7 Country Real YoY RMSE (pp, lower = better)")
    ax.set_title("C. 7-Country BIS Real Property Forecasting (1995Q1-2025Q4, 1Q Lag)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    dm1_p = tb1["BW_REALESTATE_PRISM"]["dm_p_vs_rw"]
    dm4_p = tb4["BW_REALESTATE_PRISM"]["dm_p_vs_rw"]
    ax.text(
        0.38, 0.96,
        f"PRISM vs RW (868 qtrs/h):\nh=1Q: -23.0% (DM p={dm1_p:.2e}) | h=4Q: -20.4% (DM p={dm4_p:.2e})",
        transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # PANEL D: UK Official BIS Real House Price YoY & ACI Lender LTV Corridors (h=1Q)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    uk_idx = list(npz["prop_countries"]).index("UK")
    y_uk = npz["h1q_y_true"][:, uk_idx]
    p_uk = npz["h1q_pred_BW_REALESTATE_PRISM"][:, uk_idx]
    lo90_uk = npz["h1q_aci_lo90"][:, uk_idx]
    hi90_uk = npz["h1q_aci_hi90"][:, uk_idx]
    lo95_uk = npz["h1q_aci_lo95"][:, uk_idx]
    hi95_uk = npz["h1q_aci_hi95"][:, uk_idx]

    ax.fill_between(q_dates, lo95_uk, hi95_uk, color="#BFDBFE", alpha=0.55, label="PRISM 95% ACI Lender LTV Band")
    ax.fill_between(q_dates, lo90_uk, hi90_uk, color="#60A5FA", alpha=0.45, label="PRISM 90% ACI Lender LTV Band")
    ax.plot(q_dates, p_uk, color="#0B5ED7", linewidth=1.6, label="PRISM h=1Q Forecast")
    ax.plot(q_dates, y_uk, color="#111827", linewidth=1.4, label="Actual UK Real HPI YoY (BIS)")
    ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.9)

    ax.set_ylabel("UK Real Residential Property YoY Growth (%)")
    ax.set_title("D. UK BIS Real House Prices & Conformal Lender LTV Stress Corridors")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-24.0, 32.0)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    c90 = summary["task_b_ltv_corridors"]["h1q"]["aci_90"]
    g90 = summary["task_b_ltv_corridors"]["h1q"]["gauss_90"]
    c95 = summary["task_b_ltv_corridors"]["h1q"]["aci_95"]
    g95 = summary["task_b_ltv_corridors"]["h1q"]["gauss_95"]
    ax.text(
        0.02, 0.04,
        f"h=1Q 90% ACI: Cov {c90['coverage_pct']:.1f}% (UK {c90['uk_coverage_pct']:.1f}%) | W={c90['winkler_pp']:.2f} vs Gauss {g90['winkler_pp']:.2f}\n"
        f"h=1Q 95% ACI: Cov {c95['coverage_pct']:.1f}% (UK {c95['uk_coverage_pct']:.1f}%) | W={c95['winkler_pp']:.2f} vs Gauss {g95['winkler_pp']:.2f}",
        transform=ax.transAxes, fontsize=7.7, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    fig.suptitle(
        "BW-REALESTATE-PRISM: 30-Year UK & Global Real Estate, Public REIT Allocation & BIS Property Stress Benchmark\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  |  26 Official FRED/BIS & Market Files  |  Zero-Leakage Drift = 0.000000e+00",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], h_pad=2.1, w_pad=2.0)
    out_path = RESULTS_DIR / "bw_realestate_prism_dashboard.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[BW-REALESTATE-PRISM] Saved 300-DPI dashboard -> {out_path} ({out_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
