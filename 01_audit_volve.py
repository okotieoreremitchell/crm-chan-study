import pandas as pd

FILE_PATH = "Volve production data.xlsx"
SHEET_NAME = "Daily Production Data"

df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)
df["DATEPRD"] = pd.to_datetime(df["DATEPRD"])

# 1. Basic dataset check
print("Rows, Cols:", df.shape)
print("Date range:", df["DATEPRD"].min().date(), "to", df["DATEPRD"].max().date())
print("Duplicate (well, date) rows:", df.duplicated(subset=["WELL_BORE_CODE", "DATEPRD"]).sum())

# 2. Well-role audit (catch conversion/logging edge rows)
role_summary = (
    df.groupby(["WELL_BORE_CODE", "WELL_TYPE", "FLOW_KIND"], dropna=False)
    .agg(
        rows=("DATEPRD", "count"),
        start=("DATEPRD", "min"),
        end=("DATEPRD", "max"),
        oil_non_null=("BORE_OIL_VOL", lambda s: s.notna().sum()),
        wat_non_null=("BORE_WAT_VOL", lambda s: s.notna().sum()),
        gas_non_null=("BORE_GAS_VOL", lambda s: s.notna().sum()),
        wi_non_null=("BORE_WI_VOL", lambda s: s.notna().sum()),
        bhp_non_null=("AVG_DOWNHOLE_PRESSURE", lambda s: s.notna().sum()),
    )
    .reset_index()
)
print("\n--- Well / Role Summary ---")
print(role_summary.to_string(index=False))

# 3. Shut-in & missing-BHP check on main producers
main_producers = [
    "NO 15/9-F-12 H",
    "NO 15/9-F-14 H",
    "NO 15/9-F-11 H",
    "NO 15/9-F-15 D",
    "NO 15/9-F-1 C",
]
prod_df = df[(df["WELL_BORE_CODE"].isin(main_producers)) & (df["FLOW_KIND"] == "production")].copy()
shut_in = (
    prod_df.groupby("WELL_BORE_CODE")
    .agg(
        total_days=("DATEPRD", "count"),
        zero_stream_hrs=("ON_STREAM_HRS", lambda s: (s.fillna(0) == 0).sum()),
        zero_oil_days=("BORE_OIL_VOL", lambda s: (s.fillna(0) == 0).sum()),
        missing_bhp=("AVG_DOWNHOLE_PRESSURE", lambda s: s.isna().sum()),
    )
    .reset_index()
)
print("\n--- Producer Shut-in & BHP Audit ---")
print(shut_in.to_string(index=False))

# 4. Overlap window for injectors (F-4 AH, F-5 AH) vs F-12 H & F-14 H
inj_df = df[df["FLOW_KIND"] == "injection"]
inj_dates = set(inj_df["DATEPRD"].dropna())
for well in ["NO 15/9-F-12 H", "NO 15/9-F-14 H"]:
    w_dates = set(prod_df.loc[prod_df["WELL_BORE_CODE"] == well, "DATEPRD"].dropna())
    overlap = sorted(inj_dates & w_dates)
    print(f"\nOverlap with injection ({well}): {len(overlap)} days", end="")
    if overlap:
        print(f" [{overlap[0].date()} to {overlap[-1].date()}]")
    else:
        print()
