import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.optimize import least_squares

FILE_PATH = "Volve production data.xlsx"
SHEET_NAME = "Daily Production Data"

START_DATE = pd.Timestamp("2008-02-12")
END_DATE = pd.Timestamp("2016-09-17")
IDX = pd.date_range(START_DATE, END_DATE, freq="D")

INJ_WELLS = ["NO 15/9-F-4 AH", "NO 15/9-F-5 AH"]
PROD_WELLS = ["NO 15/9-F-12 H", "NO 15/9-F-14 H"]

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

# 1. Align injector rates (missing/reindexed days set to 0.0; document in audit log)
inj_df = df[(df["WELL_BORE_CODE"].isin(INJ_WELLS)) & (df["FLOW_KIND"] == "injection")]
q_inj = (
    inj_df.pivot(index="DATEPRD", columns="WELL_BORE_CODE", values="BORE_WI_VOL")
    .reindex(IDX)
    .fillna(0.0)[INJ_WELLS]
)
I = q_inj.values

def fit_crm(I_mat, y_vec, mask):
    """Constrained two-injector CRM-tank baseline on liquid rate."""
    def sim(params):
        tau1, tau2, l1, l2, base = params
        a1 = np.exp(-1.0 / max(tau1, 1.0))
        a2 = np.exp(-1.0 / max(tau2, 1.0))
        s1 = 0.0
        s2 = 0.0
        yhat = np.zeros_like(y_vec, dtype=float)
        yhat[0] = max(y_vec[0], 0.0)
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
    rmse = np.sqrt(np.mean(resid[mask] ** 2))
    ss_res = np.sum(resid[mask] ** 2)
    ss_tot = np.sum((y_vec[mask] - np.mean(y_vec[mask])) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return res.x, yhat, resid, rmse, r2

# 2. Process producers + Chan/PNR diagnostics + CRM fit
out_rows = []
fig, axes = plt.subplots(len(PROD_WELLS), 2, figsize=(13, 8), sharex=True)

for i, well in enumerate(PROD_WELLS):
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

    mask = on_stream & (q_o > 0)
    params, yhat, resid, rmse, r2 = fit_crm(I, q_liq, mask)
    tau1, tau2, l1, l2, base = params

    # WOR & Savitzky-Golay smoothing (only on active oil days)
    wor_raw = np.where(mask, q_w / np.maximum(q_o, 1e-6), np.nan)
    wor_series = pd.Series(wor_raw, index=IDX).interpolate(limit_direction="both").values
    wor_smooth = savgol_filter(wor_series, window_length=31, polyorder=2)
    wor_deriv = np.gradient(wor_smooth)

    # PNR where BHP is valid and positive
    pnr = np.where(mask & np.isfinite(bhp) & (bhp > 0), q_liq / bhp, np.nan)

    print(
        f"{well} | tau=({tau1:.1f}, {tau2:.1f}) d | lambda=({l1:.3f}, {l2:.3f}) | "
        f"base={base:.1f} | RMSE={rmse:.1f} | R2={r2:.3f} | valid_PNR={np.isfinite(pnr).sum()}"
    )

    # Plot 1: Liquid rate vs CRM fit
    ax_l = axes[i, 0]
    ax_l.plot(IDX, q_liq, label="Observed q_liq", alpha=0.65, lw=0.9)
    ax_l.plot(IDX, yhat, label="CRM baseline", lw=1.3)
    ax_l.set_title(f"{well}: Liquid Fit (R2={r2:.3f})")
    ax_l.set_ylabel("Liquid (raw units)")
    ax_l.legend(loc="upper right", fontsize=8)
    ax_l.grid(alpha=0.3)

    # Plot 2: Smoothed WOR & rolling residual
    ax_r = axes[i, 1]
    roll_resid = pd.Series(np.where(mask, resid, np.nan), index=IDX).rolling(60, min_periods=15).mean()
    ax_r.plot(IDX, roll_resid, label="60-d rolling CRM residual", lw=1.2)
    ax_r.axhline(0.0, color="k", lw=0.8, ls="--")
    ax_r.set_title(f"{well}: Residual Drift & Smooth WOR")
    ax_r.set_ylabel("Residual")
    ax_r.legend(loc="upper left", fontsize=8)
    ax_r.grid(alpha=0.3)

    out_rows.append(pd.DataFrame({
        "date": IDX,
        "well": well,
        "on_stream": on_stream,
        "q_o": q_o,
        "q_w": q_w,
        "q_liq": q_liq,
        "crm_yhat": yhat,
        "crm_resid": resid,
        "wor_raw": wor_raw,
        "wor_smooth": wor_smooth,
        "wor_deriv": wor_deriv,
        "pnr": pnr,
    }))

axes[-1, 0].set_xlabel("Date")
axes[-1, 1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("02_crm_chan_baseline.png", dpi=150)

diag_df = pd.concat(out_rows, ignore_index=True)
diag_df.to_csv("02_crm_chan_diagnostics.csv", index=False)
print("Saved 02_crm_chan_diagnostics.csv and 02_crm_chan_baseline.png")
