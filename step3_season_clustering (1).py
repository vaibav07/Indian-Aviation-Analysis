import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency

CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
SEASONS = ["summer", "monsoon", "post_monsoon", "winter_fog"]

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df["year"] = df["Date"].dt.year

rate = df.pivot_table(index="airline", columns="season", values="bad_day", aggfunc="mean")[SEASONS] * 100
rate = rate.round(1)
counts = df.pivot_table(index="airline", columns="season", values="bad_day", aggfunc="count")[SEASONS]

print("Bad-day rate (%) by airline and season:")
print(rate)
print("\nDays observed:")
print(counts)

rows = []
for airline, group in df.groupby("airline"):
    table = pd.crosstab(group["season"], group["bad_day"])
    chi2, p, dof, _ = chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    rows.append({
        "airline": airline,
        "days": len(group),
        "chi2": round(chi2, 1),
        "p_value": p,
        "cramers_V": round(v, 3),
        "significant_5pct": p < 0.05
    })

res = pd.DataFrame(rows).sort_values("cramers_V", ascending=False)
res["p_value"] = res["p_value"].map(lambda x: f"{x:.2e}")
print("\nChi-square test per airline:")
print(res.to_string(index=False))
res.to_csv("step3_results.csv", index=False)

core_df = df[df["airline"].isin(CORE)]
by_year = core_df.pivot_table(index=["airline", "year"], columns="season", values="bad_day", aggfunc="mean")
by_year = (by_year.reindex(columns=SEASONS) * 100).round(1)
print("\nCore airlines bad-day rate (%) by year and season:")
print(by_year)

fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.imshow(rate.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(len(SEASONS)))
ax.set_xticklabels([s.replace("_", "/") for s in SEASONS])
ax.set_yticks(range(len(rate.index)))
ax.set_yticklabels(rate.index)
for i in range(rate.shape[0]):
    for j in range(rate.shape[1]):
        ax.text(j, i, f"{rate.values[i, j]:.0f}", ha="center", va="center", fontsize=9)
ax.set_title("Bad-OTP-day rate (%) by airline and season")
fig.colorbar(im, label="% of bad days")
fig.tight_layout()
fig.savefig("step3_heatmap.png", dpi=160)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
rate.loc[CORE].plot(kind="bar", ax=ax, rot=0)
ax.axhline(20, color="grey", linestyle="--", linewidth=1, label="20% baseline")
ax.set_ylabel("% bad days")
ax.set_title("Core airlines: bad-day rate by season")
ax.legend(title="season", fontsize=8)
fig.tight_layout()
fig.savefig("step3_bars.png", dpi=160)
plt.close(fig)