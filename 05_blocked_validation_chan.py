import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FILE_PATH = "Volve production data.xlsx"
SHEET_NAME = "Daily Production Data"

START_DATE = pd.Timestamp("2008-02-12")
END_DATE = pd.Timestamp("2016-09-17")
IDX = pd.date_range(START_DATE, END_DATE, freq="D")

INJ_WELLS = ["NO 15/9-F-4 AH", "NO 15/9-F-5 AH"]
PROD_WELLS = ["NO 15/9-F-14 H", "NO 15/9-F-12 H"]

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

inj_df = df[(df["WELL_BORE_CODE"].isin(INJ_WELLS)) & (df["FLOW_KIND"] == "injection")]
q_inj = (
    inj_df.pivot(index="DATEPRD", columns="WELL_BORE_CODE", values="BORE_WI_VOL")
    .reindex(IDX)
    .fillna(0.0)[INJ_WELLS]
)
I = q_inj.values


def masked_diff(arr, valid_mask):
    out = np.zeros_like(arr, dtype=float)
    both = valid_mask & np.roll(valid_mask, 1)
    both[0] = False
    out[both] = arr[both] - np.roll(arr, 1)[both]
    return out


def sim_crm_bhp_choke(params, I_mat, bhp_safe, dbhp, choke_safe, dchoke, y_init):
    tau1, tau2, l1, l2, base, c_p, c_dp, c_ch, c_dch = params
    a1 = np.exp(-1.0 / max(tau1, 1.0))
    a2 = np.exp(-1.0 / max(tau2, 1.0))
    s1 = 0.0
    s2 = 0.0
    yhat = np.zeros(len(I_mat), dtype=float)
    yhat[0] = max(y_init, 0.0)
    for t in range(1, len(I_mat)):
        s1 = a1 * s1 + (1.0 - a1) * I_mat[t, 0]
        s2 = a2 * s2 + (1.0 - a2) * I_mat[t, 1]
        ctrl = c_p * bhp_safe[t] + c_dp * dbhp[t] + c_ch * choke_safe[t] + c_dch * dchoke[t]
        yhat[t] = max(base + l1 * s1 + l2 * s2 + ctrl, 0.0)
    return yhat


def run_blocked_eval(well, train_frac=0.70):
    sub = (
        df[(df["WELL_BORE_CODE"] == well) & (df["FLOW_KIND"] == "production")]
        .set_index("DATEPRD")
        .reindex(IDX)
    )
    on_stream = sub["ON_STREAM_HRS"].fillna(0.0).values > 0
    q_o = sub["BORE_OIL_VOL"].fillna(0.0).values
    q_w = sub["BORE_WAT_VOL"].fillna(0.0).values
    q_liq = q_o + q_w
    bhp = sub["AVG_DOWNHOLE_PRESSURE"].values
    choke = sub["AVG_CHOKE_SIZE_P"].values

    bhp_valid = np.isfinite(bhp) & (bhp > 0)
    choke_valid = np.isfinite(choke) & (choke > 0)
    valid_mask = on_stream & (q_o > 0) & bhp_valid & choke_valid

    bhp_safe = np.where(bhp_valid, bhp, 0.0)
    choke_safe = np.where(choke_valid, choke, 0.0)
    dbhp = masked_diff(bhp_safe, valid_mask)
    dchoke = masked_diff(choke_safe, valid_mask)

    valid_idx = np.where(valid_mask)[0]
    cut = valid_idx[int(len(valid_idx) * train_frac)]
    train_mask = valid_mask & (np.arange(len(IDX)) < cut)
    test_mask = valid_mask & (np.arange(len(IDX)) >= cut)

    y_init = float(np.median(q_liq[train_mask])) if np.any(train_mask) else 0.0
    x0 = np.array([60.0, 200.0, 0.2, 0.2, 500.0, -10.0, 0.0, 5.0, 0.0])
    lb = np.array([5.0, 5.0, 0.0, 0.0, 0.0, -100.0, -100.0, -200.0, -200.0])
    ub = np.array([1500.0, 1500.0, 2.0, 2.0, 10000.0, 100.0, 100.0, 200.0, 200.0])

    res = least_squares(
        lambda p: (sim_crm_bhp_choke(p, I, bhp_safe, dbhp, choke_safe, dchoke, y_init) - q_liq)[train_mask],
        x0=x0,
        bounds=(lb, ub),
        max_nfev=500,
    )
    yhat = sim_crm_bhp_choke(res.x, I, bhp_safe, dbhp, choke_safe, dchoke, y_init)

    def score(m):
        err = q_liq[m] - yhat[m]
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mae = float(np.mean(np.abs(err)))
        tss = float(np.sum((q_liq[m] - np.mean(q_liq[m])) ** 2))
        r2 = 1.0 - float(np.sum(err ** 2)) / tss if tss > 0 else np.nan
        return rmse, mae, r2

    tr_rmse, tr_mae, tr_r2 = score(train_mask)
    te_rmse, te_mae, te_r2 = score(test_mask)

    # Chan WOR regime breakdown on valid_mask days
    wor = np.where(valid_mask & (q_o > 10), q_w / np.maximum(q_o, 1e-6), np.nan)
    wor_s = pd.Series(wor, index=IDX).rolling(15, center=True, min_periods=7).median()
    high_wor = (wor_s > np.nanmedian(wor_s)).values
    abs_err = np.abs(q_liq - yhat)
    hi_mae = float(np.nanmean(abs_err[valid_mask & high_wor]))
    lo_mae = float(np.nanmean(abs_err[valid_mask & (~high_wor)]))

    print(f"=== {well} (split={IDX[cut].date()}) ===")
    print(f"  Train (n={int(train_mask.sum())}): RMSE={tr_rmse:.1f}, MAE={tr_mae:.1f}, R2={tr_r2:.3f}")
    print(f"  Test  (n={int(test_mask.sum())}):  RMSE={te_rmse:.1f}, MAE={te_mae:.1f}, R2={te_r2:.3f}")
    print(f"  Abs Error by WOR regime: low_WOR MAE={lo_mae:.1f} vs high_WOR MAE={hi_mae:.1f}")
    print(f"  Params: tau=({res.x[0]:.1f},{res.x[1]:.1f}), lam=({res.x[2]:.3f},{res.x[3]:.3f}), c_p={res.x[5]:.2f}, c_ch={res.x[7]:.2f}")


for w in PROD_WELLS:
    run_blocked_eval(w, train_frac=0.70)
