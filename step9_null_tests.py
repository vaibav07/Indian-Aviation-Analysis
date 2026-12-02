"""
step9_null_tests.py — the "randomized / shuffled baseline" promised in the proposal (Methodology step 6).

Test A — Is seasonal clustering real? (circular-shift permutation test)
    For each airline, the bad-day series is rotated by a random offset R times (offsets within ~2 months
    of a whole number of years are excluded, since those would simply re-align the seasons) and
    Cramér's V (bad_day x season) is recomputed. Rotation keeps the day-to-day autocorrelation of bad
    days intact but destroys their alignment with the calendar, so it is a fairer null than the
    chi-square test (which assumes independent days — Step 5 shows they are not).

Test B — Is the classifier's skill real? (block-shuffled-label permutation test)
    Training labels are shuffled in 14-day blocks within each airline (keeps the label autocorrelation
    and the class balance), the base logistic regression is refitted, and test ROC-AUC is recorded.
    The observed test AUC is compared with this null distribution. Thresholds are train-only as always.

Outputs: step9_null_season.csv, step9_null_model.csv, step9_null_tests.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.metrics import roc_auc_score

import otp_common as oc

warnings.filterwarnings("ignore")
R_SEASON = 2000
R_MODEL = 300
BLOCK = 14
rng = np.random.default_rng(oc.RANDOM_STATE)


def cramers_v(bad: np.ndarray, season: np.ndarray) -> float:
    tab = pd.crosstab(season, bad)
    if tab.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(tab, correction=False)[0]
    return float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))


# ----------------------------------------------------------------------------- Test A
df = oc.load_long(core_only=False)
season_rows, null_season = [], {}
for a, g in df.groupby("airline"):
    g = g.sort_values("Date")
    bad, sea = g["bad_day_full"].values, g["season"].values
    n = len(bad)
    v_obs = cramers_v(bad, sea)
    # offsets close to a whole number of years would re-align the seasons, so keep (k mod 365) in [60, 305]
    cand = np.arange(30, n - 30)
    cand = cand[(cand % 365 >= 60) & (cand % 365 <= 305)]
    shifts = rng.choice(cand, size=R_SEASON, replace=True)
    v_null = np.array([cramers_v(np.roll(bad, k), sea) for k in shifts])
    null_season[a] = v_null
    chi_p = chi2_contingency(pd.crosstab(sea, bad), correction=False)[1]
    season_rows.append({"airline": a, "n_days": n, "cramers_v_observed": v_obs,
                        "null_mean": v_null.mean(), "null_95pct": np.percentile(v_null, 95),
                        "permutation_p": (1 + np.sum(v_null >= v_obs)) / (1 + R_SEASON),
                        "naive_chi2_p": chi_p})
season_res = pd.DataFrame(season_rows).sort_values("cramers_v_observed", ascending=False)
season_res.to_csv("step9_null_season.csv", index=False)
print("Test A — seasonal clustering vs circular-shift null")
print(season_res.round(4).to_string(index=False))

# ----------------------------------------------------------------------------- Test B
core = df[df.airline.isin(oc.CORE_AIRLINES)].copy()
train, test = oc.chrono_split(core)
thr = oc.train_thresholds(train)
train["y"], test["y"] = oc.label(train, thr), oc.label(test, thr)
F = oc.CAT + oc.NUM_BASE

m = oc.make_lr(oc.NUM_BASE).fit(train[F], train.y)
auc_obs = roc_auc_score(test.y, m.predict_proba(test[F])[:, 1])
pers_auc = roc_auc_score(test.y, (test.airline.map(thr) - test.prev_otp).fillna(-99))

train = train.sort_values(["airline", "Date"]).reset_index(drop=True)
blocks = [(a, np.array_split(g.index.values, max(1, len(g) // BLOCK))) for a, g in train.groupby("airline")]


def block_shuffle(y: np.ndarray) -> np.ndarray:
    out = y.copy()
    for _, bl in blocks:
        order = rng.permutation(len(bl))
        src = np.concatenate([bl[i] for i in order])
        dst = np.concatenate(bl)
        out[dst] = y[src]          # same blocks, new order -> same length, same class balance
    return out


auc_null = []
yv = train.y.values
for r in range(R_MODEL):
    ys = block_shuffle(yv)
    mm = oc.make_lr(oc.NUM_BASE).fit(train[F], ys)
    auc_null.append(roc_auc_score(test.y, mm.predict_proba(test[F])[:, 1]))
auc_null = np.array(auc_null)
model_res = pd.DataFrame([{
    "model": "LogReg (base features)", "test_AUC_observed": auc_obs, "persistence_AUC": pers_auc,
    "null_mean_AUC": auc_null.mean(), "null_95pct_AUC": np.percentile(auc_null, 95),
    "null_max_AUC": auc_null.max(), "permutation_p": (1 + np.sum(auc_null >= auc_obs)) / (1 + R_MODEL),
    "n_permutations": R_MODEL, "block_days": BLOCK}])
model_res.to_csv("step9_null_model.csv", index=False)
print("\nTest B — classifier vs block-shuffled-label null")
print(model_res.round(4).to_string(index=False))

# ----------------------------------------------------------------------------- figure
show = [a for a in oc.CORE_AIRLINES if a in null_season]
fig, axes = plt.subplots(1, len(show) + 1, figsize=(4 * (len(show) + 1), 3.6))
for ax, a in zip(axes, show):
    ax.hist(null_season[a], bins=40, color="#b0b7c3")
    vo = season_res.set_index("airline").loc[a, "cramers_v_observed"]
    ax.axvline(vo, color="crimson", lw=2, label=f"observed V={vo:.2f}")
    ax.set_title(f"{a}: circular-shift null")
    ax.set_xlabel("Cramér's V")
    ax.legend(fontsize=8)
ax = axes[-1]
ax.hist(auc_null, bins=30, color="#b0b7c3")
ax.axvline(auc_obs, color="crimson", lw=2, label=f"observed AUC={auc_obs:.3f}")
ax.axvline(0.5, color="k", ls=":")
ax.set_title("LogReg: shuffled-label null")
ax.set_xlabel("Test ROC-AUC")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("step9_null_tests.png", dpi=150)
print("Saved step9_null_season.csv, step9_null_model.csv, step9_null_tests.png")
