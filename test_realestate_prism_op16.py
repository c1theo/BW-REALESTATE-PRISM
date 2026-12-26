"""
BW-REALESTATE-PRISM: 6-Gate Hostile Causality, Integrity & Independent Replay Test Suite.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import copy
import hashlib
import json
import pathlib

import numpy as np
import pytest

from realestate_data import (
    PROP_COUNTRIES,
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

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_01_cleanroom_hygiene_and_zero_em_dashes() -> None:
    """Zero em/en dashes, zero secret prefixes, zero local paths in paper, clean AST imports."""
    secret_prefixes = [
        "sk-or-" + "v1-",
        "AIza" + "Sy",
        "gh" + "p_",
        "BEGIN " + "PRIVATE KEY",
    ]
    local_path_markers = [
        "file:" + "///",
        "/Users" + "/",
        "C:\\Users" + "\\",
    ]
    for p in sorted(ROOT.glob("*")):
        if p.suffix not in {".py", ".md"}:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        for tok in secret_prefixes:
            assert tok not in txt, f"Credential token found in {p.name}"
        if p.suffix == ".md":
            for lp in local_path_markers:
                assert lp not in txt, f"Local path leaked in {p.name}"
        if p.suffix == ".py":
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = getattr(node, "module", "") or ""
                    names = [a.name for a in getattr(node, "names", [])]
                    joined = (mod + " " + " ".join(names)).lower()
                    assert "tab" + "pfn" not in joined, f"Disallowed import in {p.name}"


def test_02_manifest_26_official_files_sha256() -> None:
    """All 26 official FRED/BIS + Yahoo Finance CSVs match pinned SHA-256 and build clean panels."""
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) == 26, f"Expected 26 pinned files, found {len(manifest)}"
    for fname, expected_sha in manifest.items():
        fp = DATA_DIR / fname
        assert fp.exists(), f"Missing pinned data file: {fname}"
        assert fp.stat().st_size > 1000
        assert _sha256(fp) == expected_sha, f"SHA-256 mismatch on {fname}"

    panels = load_realestate_panels()
    assert len(panels["m_dates"]) == 336
    assert panels["reit_excess_ret"].shape == (336, 7)
    assert np.all(np.isfinite(panels["reit_excess_ret"]))
    assert len(panels["q_dates"]) == 220
    assert panels["prop_idx"].shape == (220, 7)
    assert np.all(np.isfinite(panels["prop_yoy"]))


def test_03_live_hostile_future_corruption_zero_drift() -> None:
    """Hostile future corruption (>=2018-01 / >=2018Q1) must cause exact 0.000000e+00 pre-cutoff drift."""
    summary = json.loads((RESULTS_DIR / "bw_realestate_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["op16_hostile_audit_2015"]["pass"] is True
    assert summary["op16_hostile_audit_2015"]["max_total_drift"] == 0.0

    panels = load_realestate_panels()
    npz = np.load(RESULTS_DIR / "realestate_oos.npz", allow_pickle=False)

    m_dates = list(panels["m_dates"])
    q_dates = list(panels["q_dates"])
    m_oos_dates = [str(x) for x in npz["m_oos_dates"]]
    q_oos_dates = [str(x) for x in npz["q_oos_dates"]]

    m_cut = "2018-01"
    q_cut = "2018Q1"
    m_idx = m_dates.index(m_cut)
    q_idx = q_dates.index(q_cut)
    n_pre_m = m_oos_dates.index(m_cut)
    n_pre_q = q_oos_dates.index(q_cut)

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20180101)
    corrupted["reit_excess_ret"][m_idx:] = rng.uniform(-0.70, 1.80, size=corrupted["reit_excess_ret"][m_idx:].shape)
    corrupted["reit_daily_rv"][m_idx:] = rng.uniform(0.60, 4.00, size=corrupted["reit_daily_rv"][m_idx:].shape)
    for k in ["mort30", "dgs2", "dgs10", "baa10", "tb3", "cpi_yoy", "unrate", "houst_yoy", "permit_yoy", "cs_yoy"]:
        corrupted[k][m_idx:] += 35.0

    corrupted["prop_idx"][q_idx:] *= rng.uniform(0.15, 8.0, size=corrupted["prop_idx"][q_idx:].shape)
    corrupted["prop_yoy"][q_idx:] += 50.0
    corrupted["prop_qoq"][q_idx:] += 20.0
    for k in ["q_mort30", "q_dgs10", "q_tb3", "q_real_mort", "q_permit_yoy"]:
        corrupted[k][q_idx:] += 25.0

    res_a_cor = run_task_a_reit_backtest(corrupted, run_ml=True)
    res_b_cor = run_task_b_property_backtest(corrupted, run_ml=True)

    max_drift_a = 0.0
    for m in REIT_MODELS:
        d = float(np.max(np.abs(npz[f"W_{m}"][:n_pre_m] - res_a_cor["weights"][m][:n_pre_m])))
        max_drift_a = max(max_drift_a, d)

    max_drift_b = 0.0
    for h_key in ["h1q", "h4q"]:
        hb = res_b_cor["by_h"][h_key]
        for m in PROP_MODELS:
            d = float(np.max(np.abs(npz[f"{h_key}_pred_{m}"][:n_pre_q] - hb["preds"][m][:n_pre_q])))
            max_drift_b = max(max_drift_b, d)
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95"]:
            d = float(np.max(np.abs(npz[f"{h_key}_{bk}"][:n_pre_q] - hb[bk][:n_pre_q])))
            max_drift_b = max(max_drift_b, d)

    assert max_drift_a == 0.0, f"Task A future leakage drift={max_drift_a:.6e}"
    assert max_drift_b == 0.0, f"Task B future leakage drift={max_drift_b:.6e}"


def test_04_independent_npz_replay_and_gross_cap() -> None:
    """Independent replay of persisted NPZ arrays matches JSON summary to <1e-6 and obeys sum|w_i|<=1.0."""
    summary = json.loads((RESULTS_DIR / "bw_realestate_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "realestate_oos.npz", allow_pickle=False)

    m_dates = [str(x) for x in npz["m_oos_dates"]]
    ex_ret = npz["m_oos_excess_ret"]
    assert ex_ret.shape == (264, len(REIT_VEHICLES))

    net10_prism, _ = compute_reit_portfolio_series(npz["W_BW_REALESTATE_PRISM"], ex_ret, tc_bps=10.0)
    for m in REIT_MODELS:
        W = npz[f"W_{m}"]
        max_gross = float(np.max(np.sum(np.abs(W), axis=1)))
        assert max_gross <= 1.0 + 1e-9, f"{m} violated gross cap: {max_gross}"
        r10, _ = compute_reit_portfolio_series(W, ex_ret, tc_bps=10.0)
        r25, _ = compute_reit_portfolio_series(W, ex_ret, tc_bps=25.0)
        assert np.max(np.abs(r10 - npz[f"net10_{m}"])) < 1e-12
        assert np.max(np.abs(r25 - npz[f"net25_{m}"])) < 1e-12
        ref_r = None if m == "BW_REALESTATE_PRISM" else net10_prism
        rep = evaluate_reit_portfolio(W, ex_ret, m_dates, ref_net10=ref_r)
        ref = summary["task_a_reit_results"][m]
        for k in ["net_sharpe_10bp", "net_sharpe_25bp", "sortino_10bp", "max_dd_10bp_pct", "calmar_10bp", "ann_turnover_pct", "jk_p_vs_prism"]:
            assert abs(rep[k] - ref[k]) < 1e-6, f"Task A replay mismatch {m}.{k}: {rep[k]} vs {ref[k]}"

    for h, h_key in [(1, "h1q"), (4, "h4q")]:
        y_t = npz[f"{h_key}_y_true"]
        y_rw = npz[f"{h_key}_pred_Random_Walk_Prop"]
        assert y_t.shape == (124, len(PROP_COUNTRIES))
        for m in PROP_MODELS:
            rep = evaluate_property_forecasts(y_t, npz[f"{h_key}_pred_{m}"], y_rw, PROP_COUNTRIES, horizon_q=h)
            ref = summary["task_b_property_forecasts"][h_key][m]
            for k in ["mean_rmse_pp", "rel_rw", "uk_rmse_pp", "dm_p_vs_rw"]:
                assert abs(rep[k] - ref[k]) < 1e-6, f"Task B replay mismatch {h_key}.{m}.{k}"
        for tag, alpha in [("90", 0.10), ("95", 0.05)]:
            rep_a = evaluate_ltv_corridors(y_t, npz[f"{h_key}_aci_lo{tag}"], npz[f"{h_key}_aci_hi{tag}"], alpha, PROP_COUNTRIES)
            ref_a = summary["task_b_ltv_corridors"][h_key][f"aci_{tag}"]
            assert abs(rep_a["coverage_pct"] - ref_a["coverage_pct"]) < 1e-6
            assert abs(rep_a["winkler_pp"] - ref_a["winkler_pp"]) < 1e-6


def test_05_verified_task_a_and_task_b_dominance() -> None:
    """Verify BW_REALESTATE_PRISM ranks #1 on Task A and #1 on Task B across horizons."""
    summary = json.loads((RESULTS_DIR / "bw_realestate_prism_summary.json").read_text(encoding="utf-8"))
    ta = summary["task_a_reit_results"]
    p_a = ta["BW_REALESTATE_PRISM"]

    for m, r in ta.items():
        if m == "BW_REALESTATE_PRISM":
            continue
        assert p_a["net_sharpe_10bp"] > r["net_sharpe_10bp"], f"Not #1 SR10 vs {m}"
        assert p_a["net_sharpe_25bp"] > r["net_sharpe_25bp"], f"Not #1 SR25 vs {m}"
        assert p_a["sortino_10bp"] > r["sortino_10bp"], f"Not #1 Sortino vs {m}"
        assert p_a["calmar_10bp"] > r["calmar_10bp"], f"Not #1 Calmar vs {m}"
        assert p_a["max_dd_10bp_pct"] > r["max_dd_10bp_pct"], f"Not #1 lowest MaxDD vs {m}"

    assert abs(p_a["max_dd_10bp_pct"]) < 0.45 * abs(ta["BuyHold_REIT"]["max_dd_10bp_pct"])

    for h_key in ["h1q", "h4q"]:
        tb = summary["task_b_property_forecasts"][h_key]
        p_b = tb["BW_REALESTATE_PRISM"]
        for m, r in tb.items():
            if m == "BW_REALESTATE_PRISM":
                continue
            assert p_b["mean_rmse_pp"] < r["mean_rmse_pp"], f"Not #1 RMSE on {h_key} vs {m}"
        assert p_b["dm_p_vs_rw"] < 0.01

    c1_90 = summary["task_b_ltv_corridors"]["h1q"]["aci_90"]
    g1_90 = summary["task_b_ltv_corridors"]["h1q"]["gauss_90"]
    c1_95 = summary["task_b_ltv_corridors"]["h1q"]["aci_95"]
    g1_95 = summary["task_b_ltv_corridors"]["h1q"]["gauss_95"]
    assert c1_90["winkler_pp"] < 0.90 * g1_90["winkler_pp"]
    assert c1_95["winkler_pp"] < 0.90 * g1_95["winkler_pp"]


def test_06_dashboard_and_paper_integrity() -> None:
    """Dashboard PNG and CC-BY-4.0 paper draft exist, are non-trivial, and carry proper attribution."""
    png = RESULTS_DIR / "bw_realestate_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    paper = ROOT / "BW_REALESTATE_PRISM_PAPER.md"
    assert paper.exists() and paper.stat().st_size > 5_000
    txt = paper.read_text(encoding="utf-8")
    assert "Deen Aslam" in txt and "Theo Coleman" in txt
    assert "CC-BY-4.0" in txt
    assert "0.000000e+00" in txt
    assert "\u2014" not in txt and "\u2013" not in txt
