from pathlib import Path
import pandas as pd

files = list(Path(__file__).resolve().parent.rglob("aggregated/daily.csv"))
if not files:
    raise SystemExit("daily.csv not found")

raw = pd.read_csv(files[0], parse_dates=["Date"])

def reshape_metric(prefix, col_name):
    cols = [c for c in raw.columns if c.startswith(prefix)]
    melted = raw[["Date"] + cols].melt("Date", var_name="airline", value_name=col_name)
    melted["airline"] = melted["airline"].str.extract(r"\((.*)\)")[0]
    melted[col_name] = pd.to_numeric(melted[col_name].astype(str).str.rstrip("%"), errors="coerce")
    return melted

otp = reshape_metric("On Time Performance", "otp")
lf = reshape_metric("Passenger Load Factor", "load_factor")
lf["airline"] = lf["airline"].replace({"Air Asia India": "Air Asia"})

df = otp.merge(lf, on=["Date", "airline"], how="left")
df = df.dropna(subset=["otp"]).sort_values(["airline", "Date"]).reset_index(drop=True)

def get_season(month):
    if month in (6, 7, 8, 9):
        return "monsoon"
    elif month in (12, 1, 2):
        return "winter_fog"
    elif month in (3, 4, 5):
        return "summer"
    return "post_monsoon"

df["season"] = df["Date"].dt.month.map(get_season)
df["day_of_week"] = df["Date"].dt.day_name()

df["prev_date"] = df.groupby("airline")["Date"].shift(1)
df["prev_otp"] = df.groupby("airline")["otp"].shift(1)
gap_mask = (df["Date"] - df["prev_date"]).dt.days != 1
df.loc[gap_mask, "prev_otp"] = pd.NA

df = df[df["Date"] >= "2023-01-01"].copy()

counts = df.groupby("airline")["otp"].count()
keep = counts[counts >= 300].index
print("Usable days per airline:")
print(counts.sort_values(ascending=False))
print("Kept:", list(keep))

df = df[df["airline"].isin(keep)].copy()

thresh = df.groupby("airline")["otp"].transform(lambda s: s.quantile(0.20))
df["baseline_otp"] = df.groupby("airline")["otp"].transform("median")
df["bad_day"] = (df["otp"] < thresh).astype(int)

summary = df.pivot_table(index="airline", columns="season", values="bad_day", aggfunc="mean") * 100
print("\nBad-day rate by airline and season (%):")
print(summary.round(1))

df = df.drop(columns=["prev_date"])
df.to_csv("clean_otp_long.csv", index=False)
print("\nSaved clean_otp_long.csv:", df.shape)
