import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

FILE_PATH = "Volve production data.xlsx"
SHEET_NAME = "Daily Production Data"

START_DATE = pd.Timestamp("2008-02-12")
END_DATE = pd.Timestamp("2016-09-17")
SPLIT_DATE = pd.Timestamp("2014-12-15")
IDX = pd.date_range(START_DATE, END_DATE, freq="D")

INJ_WELLS = ["NO 15/9-F-4 AH", "NO 15/9-F-5 AH"]
PROD_WELLS = ["NO 15/9-F-12 H", "NO 15/9-F-14 H"]

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

inj_df = df[(df["WELL_BORE_CODE"].isin(INJ_WELLS)) & (df["FLOW_KIND"] == "injection")]
q_inj = (
    inj_df.pivot(index="DATEPRD", columns="WELL_BORE_CODE", values="BORE_WI_VOL")
    .reindex(IDX)
    .fillna(0.0)[INJ_WELLS]
)
I = q_inj.values


def fit_crm_segment(I_mat, y_vec, mask):
    def sim(params):
        tau1, tau2, l1, l2, base = params
        a1 = np.exp(-1.0 / max(tau1, 1.0))
        a2 = np.exp(-1.0 / max(tau2, 1.0))
        s1 = 0.0
        s2 = 0.0
        yhat = np.zeros_like(y_vec, dtype=float)
        yhat[0] = max(y_vec[mask][0], 0.0) if np.any(mask) else 0.0
        for t in range(1, len(y_vec)):
            s1 = a1 * s1 + (1.0 - a1) * I_mat[t, 0]
            s2 = a2 * s2 + (1.0 - a2) * I_mat[t, 1]
            yhat[t] = base + l1 * s1 + l2 * s2
        return yhat

    x0 = np.array([60.0, 120.0, 0.2, 0.2, max(np.nanmedian(y_vec[mask]) * 0.5, 100.0)])
    lb = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    ub = np.array([1000.0, 1000.0, 2.0, 2.0, 10000.0])
    res = least_squares(lambda p: (sim(p) - y_vec)[mask], x0=x0, bounds=(lb, ub))
    yhat = sim(res.x)
    resid = y_vec - yhat
    rmse = float(np.sqrt(np.mean(resid[mask] ** 2)))
    ss_res = float(np.sum(resid[mask] ** 2))
    ss_tot = float(np.sum((y_vec[mask] - np.mean(y_vec[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return res.x, yhat, resid, rmse, r2


def metrics_on_mask(y_vec, yhat, mask):
    err = y_vec[mask] - yhat[mask]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_vec[mask] - np.mean(y_vec[mask])) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return rmse, r2


pre_idx = IDX < SPLIT_DATE
post_idx = IDX >= SPLIT_DATE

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

    mask_all = on_stream & (q_o > 0)
    mask_pre = mask_all[pre_idx]
    mask_post = mask_all[post_idx]

    p_stat, yhat_stat, _, rmse_stat, r2_stat = fit_crm_segment(I, q_liq, mask_all)
    p_pre, yhat_pre, _, rmse_pre, r2_pre = fit_crm_segment(I[pre_idx], q_liq[pre_idx], mask_pre)
    p_post, yhat_post, _, rmse_post, r2_post = fit_crm_segment(I[post_idx], q_liq[post_idx], mask_post)

    yhat_split = np.concatenate([yhat_pre, yhat_post])
    rmse_split, r2_split = metrics_on_mask(q_liq, yhat_split, mask_all)
    rmse_post_from_stat, r2_post_from_stat = metrics_on_mask(q_liq[post_idx], yhat_stat[post_idx], mask_post)

    # Clean PNR (no divide-by-zero warning)
    pnr = np.full_like(q_liq, np.nan, dtype=float)
    valid_pnr = mask_all & np.isfinite(bhp) & (bhp > 0)
    pnr[valid_pnr] = q_liq[valid_pnr] / bhp[valid_pnr]

    print(f"=== {well} ===")
    print(
        f"  Stationary (5 params): RMSE={rmse_stat:.1f}, R2={r2_stat:.3f}, "
        f"tau=({p_stat[0]:.1f},{p_stat[1]:.1f}), lam=({p_stat[2]:.3f},{p_stat[3]:.3f})"
    )
    print(
        f"  Pre-split  (5 params): RMSE={rmse_pre:.1f}, R2={r2_pre:.3f}, "
        f"tau=({p_pre[0]:.1f},{p_pre[1]:.1f}), lam=({p_pre[2]:.3f},{p_pre[3]:.3f})"
    )
    print(
        f"  Post-split (5 params): RMSE={rmse_post:.1f}, R2={r2_post:.3f}, "
        f"tau=({p_post[0]:.1f},{p_post[1]:.1f}), lam=({p_post[2]:.3f},{p_post[3]:.3f})"
    )
    print(
        f"  Combined Split (10 params): RMSE={rmse_split:.1f}, R2={r2_split:.3f} | "
        f"Post-window Stationary RMSE={rmse_post_from_stat:.1f} (R2={r2_post_from_stat:.3f}) | "
        f"valid_PNR={int(np.sum(valid_pnr))}"
    )

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for well, ax in zip(PROD_WELLS, axes):
    sub = (
        df[(df["WELL_BORE_CODE"] == well) & (df["FLOW_KIND"] == "production")]
        .sort_values("DATEPRD")
        .set_index("DATEPRD")
    )
    active = sub[(sub["ON_STREAM_HRS"].fillna(0) > 0) & (sub["BORE_OIL_VOL"].fillna(0) > 10)].copy()
    active["wor"] = active["BORE_WAT_VOL"] / active["BORE_OIL_VOL"]
    active["wor_med15"] = active["wor"].rolling(15, center=True, min_periods=7).median()
    dt_days = active.index.to_series().diff().dt.total_seconds() / 86400.0
    active["wor_deriv"] = active["wor_med15"].diff() / dt_days
    valid = active[(active["wor_med15"] > 0) & (active["wor_deriv"] > 0)]
    ax.scatter(valid["wor_med15"], valid["wor_deriv"], s=8, alpha=0.45)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("WOR (rolling median, raw vol ratio)")
    ax.set_ylabel("d(WOR)/dt (1/day)")
    ax.set_title(f"{well} Chan Diagnostic (n={len(valid)})")
    ax.grid(True, which="both", alpha=0.25)

plt.tight_layout()
plt.savefig("03_chan_regime_check.png", dpi=150)
print("Saved 03_chan_regime_check.png")
