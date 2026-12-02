import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
SEASONS = ["summer", "monsoon", "post_monsoon", "winter_fog"]

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df = df[df["airline"].isin(CORE)].sort_values(["airline", "Date"]).reset_index(drop=True)

prev = df[["airline", "Date", "bad_day"]].copy()
prev["Date"] = prev["Date"] + pd.Timedelta(days=1)
prev = prev.rename(columns={"bad_day": "prev_bad"})
pairs = df.merge(prev, on=["airline", "Date"], how="inner")

carry_rows = []
for airline, g in pairs.groupby("airline"):
    n_bb = ((g["prev_bad"] == 1) & (g["bad_day"] == 1)).sum()
    n_b = (g["prev_bad"] == 1).sum()
    n_gb = ((g["prev_bad"] == 0) & (g["bad_day"] == 1)).sum()
    n_g = (g["prev_bad"] == 0).sum()

    p_bb = n_bb / n_b
    p_gb = n_gb / n_g
    base = g["bad_day"].mean()
    se = np.sqrt(p_bb * (1 - p_bb) / n_b)
    odds = (p_bb / (1 - p_bb)) / (p_gb / (1 - p_gb)) if 0 < p_bb < 1 and 0 < p_gb < 1 else np.nan

    carry_rows.append({
        "airline": airline,
        "day_pairs": len(g),
        "overall_bad_rate": round(base, 3),
        "P(bad|bad yesterday)": round(p_bb, 3),
        "CI95_low": round(p_bb - 1.96 * se, 3),
        "CI95_high": round(p_bb + 1.96 * se, 3),
        "P(bad|good yesterday)": round(p_gb, 3),
        "lift_vs_overall": round(p_bb / base, 2),
        "odds_ratio": round(odds, 1),
        "recovery_rate(next day good)": round(1 - p_bb, 3),
    })

carry = pd.DataFrame(carry_rows).sort_values("P(bad|bad yesterday)", ascending=False)
print("Carryover from one day to the next:")
print(carry.to_string(index=False))
carry.to_csv("step5_carryover.csv", index=False)

decay_rows = []
for k in range(1, 8):
    fut = df[["airline", "Date", "bad_day"]].copy()
    fut["Date"] = fut["Date"] - pd.Timedelta(days=k)
    fut = fut.rename(columns={"bad_day": "bad_future"})
    merged = df.merge(fut, on=["airline", "Date"], how="inner")
    merged = merged[merged["bad_day"] == 1]
    for airline, g in merged.groupby("airline"):
        decay_rows.append({
            "airline": airline,
            "lag_days": k,
            "P(bad at t+k | bad at t)": g["bad_future"].mean(),
            "n": len(g),
        })

decay = pd.DataFrame(decay_rows)
decay.to_csv("step5_decay.csv", index=False)
print("\nPersistence of a bad day:")
print(decay.pivot(index="lag_days", columns="airline", values="P(bad at t+k | bad at t)").round(2))

run_rows = []
for airline, g in df.groupby("airline"):
    g = g.sort_values("Date").reset_index(drop=True)
    is_consecutive = (g["bad_day"].shift(1) == 1) & ((g["Date"] - g["Date"].shift(1)).dt.days == 1)
    new_run = (g["bad_day"] == 1) & (~is_consecutive)
    g["run_id"] = new_run.cumsum().where(g["bad_day"] == 1)
    for _, r in g[g["bad_day"] == 1].groupby("run_id"):
        run_rows.append({
            "airline": airline,
            "start": r["Date"].min(),
            "length": len(r),
            "season": r["season"].iloc[0],
            "year": r["Date"].min().year,
            "mean_otp": r["otp"].mean(),
        })

runs = pd.DataFrame(run_rows)
runs["type"] = np.where(runs["length"] == 1, "isolated", np.where(runs["length"] >= 3, "sustained", "short (2 days)"))
runs.to_csv("step5_runs.csv", index=False)

summary = runs.groupby("airline").agg(
    streaks=("length", "size"),
    mean_len=("length", "mean"),
    max_len=("length", "max"),
    pct_isolated=("type", lambda s: (s == "isolated").mean()),
    pct_sustained=("type", lambda s: (s == "sustained").mean()),
).round(2)

bd = runs.groupby(["airline", "type"])["length"].sum().unstack(fill_value=0)
summary["pct_bad_days_in_sustained"] = (bd.get("sustained", 0) / bd.sum(axis=1)).round(2)
print("\nStreak summary:")
print(summary)

by_season = runs.groupby("season").agg(
    streaks=("length", "size"),
    mean_len=("length", "mean"),
    pct_isolated=("type", lambda s: (s == "isolated").mean()),
    pct_sustained=("type", lambda s: (s == "sustained").mean()),
).reindex(SEASONS).round(2)
print("\nStreaks by season:")
print(by_season)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(carry))
w = 0.38
ax.bar(x - w / 2, carry["P(bad|bad yesterday)"], w, label="after a BAD day", color="steelblue")
ax.bar(x + w / 2, carry["P(bad|good yesterday)"], w, label="after a GOOD day", color="orange")
ax.set_xticks(x)
ax.set_xticklabels(carry["airline"])
ax.set_ylabel("P(bad day today)")
ax.set_title("Carryover depending on yesterday")
ax.legend()
fig.tight_layout()
fig.savefig("step5_carryover.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for airline, g in decay.groupby("airline"):
    ax.plot(g["lag_days"], g["P(bad at t+k | bad at t)"], marker="o", label=airline)
ax.axhline(0.20, color="grey", linestyle="--", linewidth=1, label="~20% baseline")
ax.set_xlabel("days after a bad day")
ax.set_ylabel("P(still bad)")
ax.set_title("How quickly a bad spell fades")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("step5_decay.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 4.2))
cap = runs["length"].clip(upper=10)
for airline in CORE:
    ax.hist(cap[runs["airline"] == airline], bins=np.arange(0.5, 11.5, 1), alpha=0.55, label=airline)
ax.set_xlabel("streak length in days (10 = 10+)")
ax.set_ylabel("number of streaks")
ax.set_title("Bad-day streak lengths")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("step5_runlengths.png", dpi=160)
plt.close(fig)