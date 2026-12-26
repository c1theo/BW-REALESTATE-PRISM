"""
BW-REALESTATE-PRISM: 30-Year Official UK & Global Real Estate, Public REITs,
and BIS Real Residential Property-Price Macro-Stress Data Loader.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT

Official Public Data Corpus (25 SHA-256 Pinned Files):
  1. Task A - Public REIT & Commercial Property Vehicles (8 Daily YF CSVs, 1998-01..2025-12):
     - US Institutional REITs (5): VGSIX (Vanguard REIT), FRESX (Fidelity RE), TRREX (T. Rowe Price RE),
                                   CSRSX (Cohen & Steers Realty), DFREX (Dimensional RE)
     - UK FTSE-100 Listed Commercial REITs (2): LAND.L (Land Securities Group PLC), BLND.L (British Land PLC)
     - Defensive Cash / Short Treasury Benchmark (1): VFISX (Vanguard Short-Term Treasury)
     Every monthly REIT excess return uses exact last-trading-day EOM total returns + intra-month daily RV
     (US REITs minus VFISX; UK REITs currency-hedged minus UK 3M interbank rate IR3TIB01GBM156N / 12).
  2. Macro-Rate & Property-Cycle Indicators (10 Official FRED CSVs):
     - Market-observed (<= t-1): MORTGAGE30US, DGS2, DGS10, BAA10Y, IR3TIB01GBM156N, TB3MS
     - Strict 1-month lag (<= t-2): CPIAUCSL, UNRATE, HOUST, PERMIT
     - Strict 2-month lag (<= t-3): CSUSHPINSA (S&P/Case-Shiller US National Home Price Index)
  3. Task B - Official BIS Real Residential Property Prices (7 Official FRED/BIS Quarterly CSVs):
     - QGBR628BIS (UK), QUSR628BIS (US), QDER628BIS (DE), QFRR628BIS (FR),
       QJPR628BIS (JP), QCAR628BIS (CA), QAUR628BIS (AU)
     - Native quarterly series 1971-Q1..2025-Q4 (220 quarters x 7 countries; OOS 1995-Q1..2025-Q4 = 124 OOS quarters
       with strict 1-quarter / 3-month BIS publication lag!).
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MANIFEST_PATH = DATA_DIR / "manifest_sha256.json"

MONTHLY_START = "1998-01"
MONTHLY_END = "2025-12"
MONTHLY_OOS_START = "2004-01"

QUARTERLY_START = "1971Q1"
QUARTERLY_END = "2025Q4"
QUARTERLY_OOS_START = "1995Q1"

REIT_VEHICLES: List[str] = [
    "VGSIX",
    "FRESX",
    "TRREX",
    "CSRSX",
    "DFREX",
    "LAND_UK",
    "BLND_UK",
]

REIT_YF_MAP: Dict[str, str] = {
    "VGSIX": "VGSIX",
    "FRESX": "FRESX",
    "TRREX": "TRREX",
    "CSRSX": "CSRSX",
    "DFREX": "DFREX",
    "LAND_UK": "LAND.L",
    "BLND_UK": "BLND.L",
}

PROP_COUNTRIES: List[str] = ["UK", "US", "DE", "FR", "JP", "CA", "AU"]

BIS_PROP_CODES: Dict[str, str] = {
    "UK": "QGBR628BIS",
    "US": "QUSR628BIS",
    "DE": "QDER628BIS",
    "FR": "QFRR628BIS",
    "JP": "QJPR628BIS",
    "CA": "QCAR628BIS",
    "AU": "QAUR628BIS",
}

FRED_MACRO_CODES: List[str] = [
    "MORTGAGE30US",
    "DGS2",
    "DGS10",
    "BAA10Y",
    "IR3TIB01GBM156N",
    "TB3MS",
    "CPIAUCSL",
    "UNRATE",
    "HOUST",
    "PERMIT",
    "CSUSHPINSA",
]

YF_ALL_TICKERS: List[str] = list(REIT_YF_MAP.values()) + ["VFISX"]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_curl(url: str, dst: pathlib.Path) -> None:
    if dst.exists() and dst.stat().st_size > 100:
        return
    last_err = None
    for attempt in range(4):
        try:
            subprocess.run(["curl.exe", "-sSL", "--max-time", "35", "-o", str(dst), url], check=True)
            if dst.exists() and dst.stat().st_size > 100:
                time.sleep(0.16)
                return
        except Exception as e:
            last_err = e
            if dst.exists():
                dst.unlink(missing_ok=True)
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _yf_fname(ticker: str) -> str:
    return f"YF_{ticker.replace('.', '_')}.csv"


def ensure_data_downloaded(force_manifest: bool = False) -> Dict[str, str]:
    """Download all 26 official FRED/BIS + Yahoo Finance files and pin exact 64-hex SHA-256."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_fred = FRED_MACRO_CODES + list(BIS_PROP_CODES.values())
    for code in all_fred:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        _download_curl(url, DATA_DIR / f"{code}.csv")

    for tkr in YF_ALL_TICKERS:
        dst = DATA_DIR / _yf_fname(tkr)
        if not dst.exists() or dst.stat().st_size < 100:
            df = yf.Ticker(tkr).history(start="1997-10-01", end="2026-01-05", auto_adjust=True)
            df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = df.index.tz_localize(None)
            df.index.name = "Date"
            df.to_csv(dst)
            time.sleep(0.12)

    expected = sorted([f"{c}.csv" for c in all_fred] + [_yf_fname(t) for t in YF_ALL_TICKERS])
    manifest: Dict[str, str] = {}
    for fname in expected:
        p = DATA_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing real-estate data file: {p}")
        manifest[fname] = sha256_file(p)

    if force_manifest or not MANIFEST_PATH.exists():
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError("SHA-256 manifest mismatch against raw real-estate data files!")
    return manifest


def _read_fred_series(code: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / f"{code}.csv")
    dcol, vcol = df.columns[0], df.columns[1]
    s = pd.to_numeric(df[vcol], errors="coerce")
    s.index = pd.to_datetime(df[dcol])
    return s.dropna().sort_index()


def _read_yf_close(ticker: str) -> pd.Series:
    df = pd.read_csv(DATA_DIR / _yf_fname(ticker), parse_dates=["Date"], index_col="Date")
    return pd.to_numeric(df["Close"], errors="coerce").dropna().sort_index()


def _daily_eom_and_rv(s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    s_pos = s[s > 0.0].copy()
    ym = s_pos.index.to_period("M")
    eom = s_pos.groupby(ym).last()
    dlog = np.log(s_pos / s_pos.shift(1)).clip(-0.45, 0.45)
    rv = dlog.groupby(ym).apply(
        lambda x: float(np.sqrt(np.sum(np.square(x.dropna().values)))) * np.sqrt(12.0)
        if x.dropna().shape[0] >= 5 else np.nan
    )
    return eom, rv


def load_realestate_panels() -> Dict[str, object]:
    """
    Load BOTH strictly aligned panels:
      1. Monthly REIT & Macro Panel (1998-01..2025-12, T=336, OOS=2004-01..2025-12 = 264 mos)
      2. Quarterly BIS G7+UK+AU Real Property Price Panel (1971Q1..2025Q4, Q=220, OOS=1995Q1..2025Q4 = 124 qtrs)
    """
    ensure_data_downloaded(force_manifest=False)

    # --- 1. Monthly REIT & Macro Panel ---
    m_periods = pd.period_range(MONTHLY_START, MONTHLY_END, freq="M")
    m_ext = pd.period_range("1997-01", MONTHLY_END, freq="M")
    T = len(m_periods)
    N = len(REIT_VEHICLES)

    vfisx_eom, _ = _daily_eom_and_rv(_read_yf_close("VFISX"))
    uk3m = _read_fred_series("IR3TIB01GBM156N").groupby(lambda x: x.to_period("M")).last().reindex(m_ext).ffill()

    reit_excess_ret = np.zeros((T, N), dtype=np.float64)
    reit_total_ret = np.zeros((T, N), dtype=np.float64)
    reit_daily_rv = np.zeros((T, N), dtype=np.float64)

    for j, vname in enumerate(REIT_VEHICLES):
        tkr = REIT_YF_MAP[vname]
        eom, rv = _daily_eom_and_rv(_read_yf_close(tkr))
        for i, p in enumerate(m_periods):
            p_prev = p - 1
            r_tot = float(eom.loc[p] / eom.loc[p_prev]) - 1.0
            if vname.endswith("_UK"):
                # Currency-hedged UK commercial REIT excess return over UK 3M rate
                r_rf = (float(uk3m.loc[p_prev]) / 100.0) / 12.0
            else:
                # US institutional REIT excess return over VFISX short Treasury
                r_rf = float(vfisx_eom.loc[p] / vfisx_eom.loc[p_prev]) - 1.0
            reit_total_ret[i, j] = r_tot
            reit_excess_ret[i, j] = r_tot - r_rf
            reit_daily_rv[i, j] = float(rv.loc[p])

    # Macro-rate & property-cycle series (monthly EOM; engine enforces strict publication lags!)
    def _fred_monthly(code: str) -> pd.Series:
        s = _read_fred_series(code)
        return s.groupby(s.index.to_period("M")).last().reindex(m_ext).ffill()

    mort30_s = _fred_monthly("MORTGAGE30US")
    dgs2_s = _fred_monthly("DGS2")
    dgs10_s = _fred_monthly("DGS10")
    baa10_s = _fred_monthly("BAA10Y")
    cpi_s = _fred_monthly("CPIAUCSL")
    unrate_s = _fred_monthly("UNRATE")
    houst_s = _fred_monthly("HOUST")
    permit_s = _fred_monthly("PERMIT")
    cs_s = _fred_monthly("CSUSHPINSA")
    tb3_s = _fred_monthly("TB3MS")

    # Compute YoY CPI & Case-Shiller causally on m_ext then slice m_periods
    cpi_yoy_ext = 100.0 * (cpi_s / cpi_s.shift(12) - 1.0)
    cs_yoy_ext = 100.0 * (cs_s / cs_s.shift(12) - 1.0)
    permit_yoy_ext = 100.0 * (permit_s / permit_s.shift(12) - 1.0)
    houst_yoy_ext = 100.0 * (houst_s / houst_s.shift(12) - 1.0)

    # --- 2. Quarterly BIS Real Property Price Panel (1971Q1..2025Q4, 7 countries) ---
    q_periods = pd.period_range(QUARTERLY_START, QUARTERLY_END, freq="Q")
    q_ext = pd.period_range("1970Q1", QUARTERLY_END, freq="Q")
    Q = len(q_periods)
    C = len(PROP_COUNTRIES)

    prop_idx = np.zeros((Q, C), dtype=np.float64)
    prop_yoy = np.zeros((Q, C), dtype=np.float64)
    prop_qoq = np.zeros((Q, C), dtype=np.float64)

    for j, ctry in enumerate(PROP_COUNTRIES):
        s = _read_fred_series(BIS_PROP_CODES[ctry])
        sq = s.groupby(s.index.to_period("Q")).last().reindex(q_ext)
        if sq.isna().any():
            missing_q = [str(x) for x in q_ext[sq.isna()]]
            raise ValueError(f"Missing BIS property quarters for {ctry}: {missing_q[:5]}")
        for i, qp in enumerate(q_periods):
            v = float(sq.loc[qp])
            v_prev1 = float(sq.loc[qp - 1])
            v_prev4 = float(sq.loc[qp - 4])
            prop_idx[i, j] = v
            prop_qoq[i, j] = 100.0 * (v / v_prev1 - 1.0)
            prop_yoy[i, j] = 100.0 * (v / v_prev4 - 1.0)

    # Quarterly macro controls (1971Q1..2025Q4) for Task B
    def _fred_quarterly(code: str) -> np.ndarray:
        s = _read_fred_series(code)
        sq = s.groupby(s.index.to_period("Q")).last().reindex(q_ext).ffill().bfill()
        return np.array([float(sq.loc[qp]) for qp in q_periods], dtype=np.float64)

    q_mort30 = _fred_quarterly("MORTGAGE30US")
    q_dgs10 = _fred_quarterly("DGS10")
    q_tb3 = _fred_quarterly("TB3MS")
    q_cpi_raw = _read_fred_series("CPIAUCSL")
    q_cpi_q = q_cpi_raw.groupby(q_cpi_raw.index.to_period("Q")).last().reindex(q_ext).ffill()
    q_cpi_yoy = np.array([100.0 * (float(q_cpi_q.loc[qp]) / float(q_cpi_q.loc[qp - 4]) - 1.0) for qp in q_periods], dtype=np.float64)
    q_real_mort = q_mort30 - q_cpi_yoy
    q_permit_raw = _read_fred_series("PERMIT")
    q_permit_q = q_permit_raw.groupby(q_permit_raw.index.to_period("Q")).last().reindex(q_ext).ffill()
    q_permit_yoy = np.array([100.0 * (float(q_permit_q.loc[qp]) / float(q_permit_q.loc[qp - 4]) - 1.0) for qp in q_periods], dtype=np.float64)

    oos_m_mask = np.array([str(p) >= MONTHLY_OOS_START for p in m_periods])
    reit_diag = {}
    for j, vname in enumerate(REIT_VEHICLES):
        r = reit_excess_ret[oos_m_mask, j]
        reit_diag[vname] = {
            "ticker": REIT_YF_MAP[vname],
            "oos_ann_ret_pct": round(100.0 * float(np.mean(r) * 12.0), 2),
            "oos_ann_vol_pct": round(100.0 * float(np.std(r, ddof=1) * np.sqrt(12.0)), 2),
            "oos_sharpe": round(float(np.mean(r) / np.std(r, ddof=1) * np.sqrt(12.0)), 3),
            "oos_lag1_ac": round(float(np.corrcoef(r[:-1], r[1:])[0, 1]), 4),
        }

    return {
        "m_dates": [str(p) for p in m_periods],
        "reit_vehicles": REIT_VEHICLES,
        "reit_excess_ret": reit_excess_ret,
        "reit_total_ret": reit_total_ret,
        "reit_daily_rv": reit_daily_rv,
        "mort30": mort30_s.reindex(m_periods).values.astype(np.float64),
        "dgs2": dgs2_s.reindex(m_periods).values.astype(np.float64),
        "dgs10": dgs10_s.reindex(m_periods).values.astype(np.float64),
        "baa10": baa10_s.reindex(m_periods).values.astype(np.float64),
        "tb3": tb3_s.reindex(m_periods).values.astype(np.float64),
        "cpi_yoy": cpi_yoy_ext.reindex(m_periods).values.astype(np.float64),
        "unrate": unrate_s.reindex(m_periods).values.astype(np.float64),
        "houst_yoy": houst_yoy_ext.reindex(m_periods).values.astype(np.float64),
        "permit_yoy": permit_yoy_ext.reindex(m_periods).values.astype(np.float64),
        "cs_yoy": cs_yoy_ext.reindex(m_periods).values.astype(np.float64),
        "reit_diagnostics": reit_diag,
        "q_dates": [str(qp) for qp in q_periods],
        "prop_countries": PROP_COUNTRIES,
        "prop_idx": prop_idx,
        "prop_yoy": prop_yoy,
        "prop_qoq": prop_qoq,
        "q_mort30": q_mort30,
        "q_dgs10": q_dgs10,
        "q_tb3": q_tb3,
        "q_real_mort": q_real_mort,
        "q_permit_yoy": q_permit_yoy,
    }


if __name__ == "__main__":
    manifest = ensure_data_downloaded(force_manifest=True)
    panels = load_realestate_panels()
    print(f"[BW-REALESTATE-PRISM] Pinned {len(manifest)} official files")
    print(f"Monthly REITs: {panels['m_dates'][0]}..{panels['m_dates'][-1]} (T={len(panels['m_dates'])}, OOS={MONTHLY_OOS_START})")
    for v, info in panels["reit_diagnostics"].items():
        print(f"  {v:8s} ({info['ticker']:6s}): AnnRet={info['oos_ann_ret_pct']:+5.2f}% | Vol={info['oos_ann_vol_pct']:5.2f}% | SR={info['oos_sharpe']:+5.3f} | ac1={info['oos_lag1_ac']:+.4f}")
    print(f"Quarterly BIS Real Property: {panels['q_dates'][0]}..{panels['q_dates'][-1]} (Q={len(panels['q_dates'])}, OOS={QUARTERLY_OOS_START}, 7 countries={PROP_COUNTRIES})")
