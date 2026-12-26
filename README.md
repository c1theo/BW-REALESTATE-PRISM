# BW-REALESTATE-PRISM

**30-Year Zero-Leakage UK & Global Real Estate, Public REIT Macro-Rate Allocation, and Conformal Lender LTV Stress Corridors (1971-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (Code) / CC-BY-4.0 (Preprint #102 & Figures)

![BW-REALESTATE-PRISM Dashboard](results/bw_realestate_prism_dashboard.png)

## Verified Out-of-Sample Highlights (Exact `0.000000e+00` Hostile Future-Corruption Drift)

- **Official 26-File SHA-256 Pinned Corpus (`data/manifest_sha256.json`):** 11 FRED macro/housing/rates CSVs, 7 FRED/BIS quarterly real residential property indices (`UK, US, DE, FR, JP, CA, AU`; `1971Q1-2025Q4`, `124` OOS quarters = `868` country-quarters/horizon under strict 1Q BIS lag), and 8 daily US REIT + UK FTSE-100 commercial REIT + Treasury fund CSVs (`VGSIX, FRESX, TRREX, CSRSX, DFREX, LAND.L, BLND.L, VFISX`; `1998-01` to `2025-12`, `264` OOS months `2004-01` to `2025-12`).
- **Task A (8 Public REIT Models, `sum |w_i| <= 1.0`, `10/25 bps` TC):** `BW_REALESTATE_PRISM` is **unanimous #1 of 8** on Net Sharpe @ 10 bps (`+0.406`), Net Sharpe @ 25 bps (`+0.381`), Sortino (`+0.59`), Calmar (`0.15`), CER (`+2.60%`), and **#1 lowest Max Drawdown (`-27.4%`, `2.65x` tighter than BuyHold US REITs `-72.6%` and `2.69x` tighter than Equal-Weight US+UK REITs `-73.9%`)** across 2008 GFC (`-27.4%`), 2020 COVID (`-20.2%`), and 2022-24 CRE rate shock (`-16.7%`).
- **Task B (6 BIS Property Models, `868` obs/h):** `BW_REALESTATE_PRISM` is **unanimous #1 of 6** on Cross-7 RMSE at both `h=1Q` (`2.695 pp`, `-23.0%` vs RW `3.501 pp`, DM `p=1.34e-05`; UK `3.579 pp`) and `h=4Q` (`4.924 pp`, `-20.4%` vs RW `6.184 pp`, `p=2.11e-03`; UK `6.492 pp`), and **#1** 2-horizon mean (`3.810 pp`).
- **Lender LTV Multiplicative ACI Corridors:** Sweeps Static Gaussian RW **4-for-4** on Winkler sharpness (`h=1Q`: `-22.6%` at 90% [UK Cov `90.32%`] and `-23.2%` at 95% [UK Cov `95.16%`]).
- **Reproduce & Verify:** `python -m pytest -v test_realestate_prism_op16.py` (`6/6 PASS`, `0` warnings).
