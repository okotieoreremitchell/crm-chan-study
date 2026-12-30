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
    """Difference only between consecutive valid days; 0.0 elsewhere (no shut-in smear)."""
    out = np.zeros_like(arr, dtype=float)
    both = valid_mask & np.roll(valid_mask, 1)
    both[0] = False
    out[both] = arr[both] - np.roll(arr, 1)[both]
    return out


def eval_metrics(y, yhat, mask, k):
    err = y[mask] - yhat[mask]
    n = int(np.sum(mask))
    rss = float(np.sum(err ** 2))
    tss = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    rmse = float(np.sqrt(rss / n))
    r2 = 1.0 - rss / tss if tss > 0 else np.nan
    bic = n * np.log(max(rss / n, 1e-12)) + k * np.log(max(n, 1))
    return rmse, r2, bic


def fit_model(I_mat, y_vec, bhp_vec, choke_vec, mask, mode="crm"):
    bhp_valid = np.isfinite(bhp_vec) & (bhp_vec > 0)
    choke_valid = np.isfinite(choke_vec) & (choke_vec > 0)

    bhp_safe = np.where(bhp_valid, bhp_vec, 0.0)
    choke_safe = np.where(choke_valid, choke_vec, 0.0)
    dbhp = masked_diff(bhp_safe, mask & bhp_valid)
    dchoke = masked_diff(choke_safe, mask & choke_valid)

    # Fit only on days where required covariates are actually observed (honest sample size)
    if mode == "crm":
        fit_mask = mask
        k = 5
    elif mode == "crm_bhp":
        fit_mask = mask & bhp_valid
        k = 7
    elif mode == "crm_bhp_choke":
        fit_mask = mask & bhp_valid & choke_valid
        k = 9
    else:
        raise ValueError(f"Unknown mode: {mode}")

    def sim(params):
        tau1, tau2, l1, l2, base, c_p, c_dp, c_ch, c_dch = params
        a1 = np.exp(-1.0 / max(tau1, 1.0))
        a2 = np.exp(-1.0 / max(tau2, 1.0))
        s1 = 0.0
        s2 = 0.0
        yhat = np.zeros_like(y_vec, dtype=float)
        yhat[0] = max(y_vec[fit_mask][0], 0.0) if np.any(fit_mask) else 0.0
        for t in range(1, len(y_vec)):
            s1 = a1 * s1 + (1.0 - a1) * I_mat[t, 0]
            s2 = a2 * s2 + (1.0 - a2) * I_mat[t, 1]
            ctrl = 0.0
            if mode in ("crm_bhp", "crm_bhp_choke"):
                ctrl += c_p * bhp_safe[t] + c_dp * dbhp[t]
            if mode == "crm_bhp_choke":
                ctrl += c_ch * choke_safe[t] + c_dch * dchoke[t]
            yhat[t] = max(base + l1 * s1 + l2 * s2 + ctrl, 0.0)
        return yhat

    x0 = np.array([30.0, 120.0, 0.2, 0.2, 500.0, 0.0, 0.0, 0.0, 0.0])
    lb = np.array([5.0, 5.0, 0.0, 0.0, 0.0, -100.0, -100.0, -200.0, -200.0])
    ub = np.array([1500.0, 1500.0, 2.0, 2.0, 10000.0, 100.0, 100.0, 200.0, 200.0])
    if mode == "crm":
        lb[5:], ub[5:] = -1e-9, 1e-9
    elif mode == "crm_bhp":
        lb[7:], ub[7:] = -1e-9, 1e-9

    res = least_squares(lambda p: (sim(p) - y_vec)[fit_mask], x0=x0, bounds=(lb, ub), max_nfev=400)
    yhat = sim(res.x)
    rmse, r2, bic = eval_metrics(y_vec, yhat, fit_mask, k)
    return res.x, int(np.sum(fit_mask)), rmse, r2, bic


for well in PROD_WELLS:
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
    mask = on_stream & (q_o > 0)

    print(f"=== {well} ===")
    for mode in ("crm", "crm_bhp", "crm_bhp_choke"):
        p, n, rmse, r2, bic = fit_model(I, q_liq, bhp, choke, mask, mode=mode)
        print(
            f"  {mode:13s} | n={n:4d} | RMSE={rmse:7.1f} | R2={r2:6.3f} | BIC={bic:9.1f} | "
            f"tau=({p[0]:5.1f},{p[1]:6.1f}) | lam=({p[2]:.3f},{p[3]:.3f}) | "
            f"c_p={p[5]:6.2f}, c_ch={p[7]:6.2f}"
        )

