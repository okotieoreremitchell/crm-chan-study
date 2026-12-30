# Volve CRM–Chan Diagnostic Study

Physics-based diagnostic workflow evaluating Capacitance-Resistance Modeling (CRM), operational controls (BHP and choke), and Chan water-oil-ratio (WOR) diagnostics on the Equinor Volve `Daily Production Data` workbook without synthetic data.

## Scope & Data Integrity
- **Source:** Equinor Volve `Daily Production Data` (15,634 rows, 0 duplicate well-date records, `2007-09-01` to `2016-12-01`).
- **Primary overlap:** 3,056-day window (`2008-02-12` to `2016-09-17`) linking injectors `NO 15/9-F-4 AH` and `NO 15/9-F-5 AH` with producers `NO 15/9-F-12 H` and `NO 15/9-F-14 H`.
- **Units & masking:** Raw workbook headers/units are preserved as-is; shut-ins (`ON_STREAM_HRS <= 0` or `BORE_OIL_VOL <= 0`) are masked before `WOR` and `PNR` calculations, and differences are masked across missing intervals rather than forward/backward-filled across long shut-ins.
- **Exclusions / footnotes:** `NO 15/9-F-1 C` (2 `WI` production rows), `NO 15/9-F-5 AH` (144 late `OP` rows and 16 `WI` production rows, all missing BHP), and `NO 15/9-F-12 H` sparse BHP coverage (30.4% > 0, `n = 924`).

## Workflow & Verified Results
1. **`01_audit_volve.py`:** Confirmed overlap, shut-in counts, and metadata anomalies.
2. **`02_crm_chan_diagnostics.py`:** Stationary 2-injector CRM baseline (`R^2 = 0.252` on `F-12 H`, `0.274` on `F-14 H`) with `tau1` boundary-pinned at `1.0 d` and rolling-residual drift; exports `02_crm_chan_diagnostics.csv` and `02_crm_chan_baseline.png`.
3. **`03_regime_split_chan.py`:** Documented the Dec 2014 shut-in/workover reset on `F-12 H` (post-window stationary `R^2 = -71.565`), while showing a single calendar split does not rescue `F-14 H` (post-split `R^2 = 0.159`); exports `03_chan_regime_check.png`.
4. **`04_choke_crm_check.py`:** On `F-14 H` (`n = 2,702`), adding BHP (`BIC` `37724.9` -> `37191.1`) and choke (`BIC` `36807.8`, 11.5% RMSE drop from `1012.1` to `896.1`) unpinned `tau1` (`5.0` -> `66.1 d`) with physically signed `c_p = -25.90` and `c_ch = +8.14`.
5. **`05_blocked_validation_chan.py`:** Chronological 70/30 split exposed severe out-of-sample drift on `F-14 H` (train `RMSE = 929.8`, test `RMSE = 1343.0`, test `R^2 = -7.487`, high-`WOR` MAE 1.25x low-`WOR` MAE).
6. **`06_persistence_check.py`:** Showed `F-14 H` test error is heavily driven by a `-902.7` mean shift (`4338.0` -> `3435.3`; constant train-mean `RMSE = 1013.6`, bias share ~79.3% of MSE), and `crm_bhp_choke` (`1343.0`) underperformed even that naive baseline.

## Failure Modes & Limitations (No Spin)
- **Censoring & sign inversion (`F-12 H`):** Sparse BHP (`n = 924`) produces wrong-sign `c_p` (`+3.56` in-sample, `+2.44` in blocked split) and bound pinning; treat `F-12 H` as a censored intervention case study, not a parameter-estimation benchmark.
- **Collinearity & drift:** Unregularized `CRM + BHP + Choke` allowed `lam2 -> 0.000` in blocked splits and amplified late-life forecast error under rising `WOR`.
- **Merged-split caveat:** Combined pre/post `R^2` metrics double the parameter count (10 vs. 5) and reflect large level shifts rather than stationary tank accuracy.

## Reproducibility
Run scripts sequentially from the repository root with Python 3.13 (`pandas`, `numpy`, `scipy`, `matplotlib`, `openpyxl`):
```powershell
python 01_audit_volve.py
python 02_crm_chan_diagnostics.py
python 03_regime_split_chan.py
python 04_choke_crm_check.py
python 05_blocked_validation_chan.py
python 06_persistence_check.py
