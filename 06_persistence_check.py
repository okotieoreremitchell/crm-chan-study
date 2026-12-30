import numpy as np
import pandas as pd

FILE_PATH = "Volve production data.xlsx"
SHEET_NAME = "Daily Production Data"
START_DATE = pd.Timestamp("2008-02-12")
END_DATE = pd.Timestamp("2016-09-17")
IDX = pd.date_range(START_DATE, END_DATE, freq="D")

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

sub = (
    df[(df["WELL_BORE_CODE"] == "NO 15/9-F-14 H") & (df["FLOW_KIND"] == "production")]
    .set_index("DATEPRD")
    .reindex(IDX)
)
valid = (
    (sub["ON_STREAM_HRS"].fillna(0.0).values > 0)
    & (sub["BORE_OIL_VOL"].fillna(0.0).values > 0)
    & np.isfinite(sub["AVG_DOWNHOLE_PRESSURE"].values)
    & (sub["AVG_DOWNHOLE_PRESSURE"].values > 0)
    & np.isfinite(sub["AVG_CHOKE_SIZE_P"].values)
    & (sub["AVG_CHOKE_SIZE_P"].values > 0)
)
q_liq = (sub["BORE_OIL_VOL"].fillna(0.0) + sub["BORE_WAT_VOL"].fillna(0.0)).values
valid_idx = np.where(valid)[0]
cut = valid_idx[int(len(valid_idx) * 0.70)]
train_mask = valid & (np.arange(len(IDX)) < cut)
test_mask = valid & (np.arange(len(IDX)) >= cut)

train_mean = float(np.mean(q_liq[train_mask]))
test_y = q_liq[test_mask]
test_mean = float(np.mean(test_y))
persist_rmse = float(np.sqrt(np.mean((test_y - train_mean) ** 2)))
test_std = float(np.std(test_y))
print(f"Train mean: {train_mean:.1f} | Test mean: {test_mean:.1f} | Test std: {test_std:.1f}")
print(f"Constant train-mean test RMSE: {persist_rmse:.1f} | Bias (train_mean - test_mean): {train_mean - test_mean:.1f}")
