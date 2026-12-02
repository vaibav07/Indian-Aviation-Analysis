"""
Step 6 of the methodology (the two parts that were still outstanding):

  PART A  Compare airlines with HIGH vs LOW seasonal exposure
          A1. Score each airline's seasonal exposure and test it against chance (block-permutation test)
          A2. Compare what the models and carryover analysis find for the two groups
  PART B  Shuffled-label baseline: is the model's score real, or could random labels do as well?

Input : clean_otp_long.csv  (from step1_2_prepare_data.py, same folder)
Output: step6_exposure.csv, step6_groups.csv, step6_shuffle_summary.csv, step6_exposure.png, step6_shuffle.png

Same data, features, bad-day definition (train-period thresholds) and chronological split as step4_classifier.py.
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

# ------------------------------ settings ------------------------------
CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
EXCLUDE = ["GoAir"]                       # near-constant OTP in the source (data-quality problem)
SEASONS = ["summer", "monsoon", "post_monsoon", "winter_fog"]
BAD_DAY_QUANTILE = 0.20
TEST_START = "2025-09-01"
SEED = 42
N_BLOCK_PERM = 2000                       # permutations for the exposure test
N_BOOT = 1000                             # month-block bootstrap resamples for group comparisons
N_SHUF_LR = 300                           # shuffled-label runs, logistic regression
N_SHUF_RF = 60                            # shuffled-label runs, random forest (slower)
rng = np.random.default_rng(SEED)
# ----------------------------------------------------------------------

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"]).sort_values(["airline", "Date"]).reset_index(drop=True)
df["roll7_prev"] = df.groupby("airline")["otp"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
train_mask = df["Date"] < TEST_START
thr = df[train_mask].groupby("airline")["otp"].quantile(BAD_DAY_QUANTILE)        # thresholds from TRAIN period only
df["bad"] = (df["otp"] < df["airline"].map(thr)).astype(int)

# =====================================================================
# PART A1: seasonal exposure score (training period only) + block-permutation test
# =====================================================================
# Exposure = standard deviation (in percentage points) of an airline's four seasonal bad-day rates.
# 0 = bad days spread evenly across seasons; larger = more seasonal.
tr = df[train_mask & ~df["airline"].isin(EXCLUDE)].copy()
tr["block"] = tr["Date"].dt.to_period("M").astype(str)

def exposure_sd(bad, season_idx):
    n = np.bincount(season_idx, minlength=4)
    k = np.bincount(season_idx, weights=bad, minlength=4)
    return float(np.std(100 * k / np.maximum(n, 1)))

rows = []
for a, g in tr.groupby("airline"):
    if len(g) < 300:
        continue
    s_idx = g["season"].map({s: i for i, s in enumerate(SEASONS)}).values
    obs = exposure_sd(g["bad"].values, s_idx)
    rates = g.groupby("season")["bad"].mean().reindex(SEASONS) * 100
    ct = pd.crosstab(g["season"], g["bad"])
    chi2 = chi2_contingency(ct)[0]
    v = np.sqrt(chi2 / len(g))
    # Null: keep each calendar month's days together (so spells stay intact) and shuffle which SEASON each month carries
    blocks, b_idx = np.unique(g["block"].values, return_inverse=True)
    b_season = np.array([s_idx[b_idx == b][0] for b in range(len(blocks))])
    bad = g["bad"].values
    null = np.array([exposure_sd(bad, rng.permutation(b_season)[b_idx]) for _ in range(N_BLOCK_PERM)])
    p = (1 + (null >= obs).sum()) / (1 + N_BLOCK_PERM)
    rows.append({"airline": a, "days": len(g), **{f"{s}_%": round(rates[s], 1) for s in SEASONS},
                 "exposure_SD_pp": round(obs, 1), "range_pp": round(rates.max() - rates.min(), 1),
                 "cramers_V": round(v, 3), "chance_SD_mean": round(null.mean(), 1), "chance_SD_95th": round(np.percentile(null, 95), 1),
                 "block_perm_p": round(p, 4)})
expo = pd.DataFrame(rows).sort_values("exposure_SD_pp", ascending=False).reset_index(drop=True)
expo.to_csv("step6_exposure.csv", index=False)
print("A1. Seasonal exposure (training period, bad-day rate % by season; SD of those four rates = exposure)\n")
print(expo.to_string(index=False), "\n")
print("chance_SD_* = what exposure you would see if season did NOT matter, keeping each month's days together.\n")

# Groups: among the core airlines, the two with the highest exposure vs the two with the lowest
core_rank = expo[expo["airline"].isin(CORE)].sort_values("exposure_SD_pp", ascending=False)["airline"].tolist()
HIGH, LOW = core_rank[:2], core_rank[2:]
group_of = {a: "High exposure" for a in HIGH} | {a: "Low exposure" for a in LOW}
print(f"Core airlines ranked by exposure: {core_rank}\nHIGH-exposure group: {HIGH}\nLOW-exposure group : {LOW}\n")

fig, ax = plt.subplots(figsize=(7.5, 4))
cols = ["#36454F" if a in HIGH else "#BF9B30" if a in LOW else "#b5b5b5" for a in expo["airline"]]
ax.bar(expo["airline"], expo["exposure_SD_pp"], color=cols)
ax.plot(range(len(expo)), expo["chance_SD_95th"], "k_", markersize=22, label="95th percentile expected by chance")
ax.set_ylabel("Seasonal exposure (SD of seasonal bad-day rates, pp)")
ax.set_title("Seasonal exposure by airline (dark = high group, gold = low group, grey = not in core)", fontsize=9)
ax.legend(fontsize=8); plt.xticks(rotation=20)
fig.tight_layout(); fig.savefig("step6_exposure.png", dpi=160); plt.close(fig)

# =====================================================================
# PART A2: compare the two groups (core airlines, same setup as step 4)
# =====================================================================
m = df[df["airline"].isin(CORE)].copy()
m = m.dropna(subset=["prev_otp", "roll7_prev", "load_factor"])
m["group"] = m["airline"].map(group_of)
m["month"] = m["Date"].dt.to_period("M").astype(str)
train, test = m[m["Date"] < TEST_START], m[m["Date"] >= TEST_START].reset_index(drop=True)
y_tr, y_te = train["bad"].values, test["bad"].values
CAT_ALL = ["airline", "season", "day_of_week"]; NUM = ["prev_otp", "load_factor", "roll7_prev"]

def encode(cat):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat), ("n", StandardScaler(), NUM)], sparse_threshold=0)
    pre.fit(train[cat + NUM])
    return pre.transform(train[cat + NUM]), pre.transform(test[cat + NUM])

LR = lambda: LogisticRegression(max_iter=2000, class_weight="balanced")
RF = lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1)
X_full = encode(CAT_ALL)
X_noseason = encode([c for c in CAT_ALL if c != "season"])
proba = {}
for name, mk in [("LogReg", LR), ("RandomForest", RF)]:
    proba[(name, "with season")] = mk().fit(X_full[0], y_tr).predict_proba(X_full[1])[:, 1]
    proba[(name, "without season")] = mk().fit(X_noseason[0], y_tr).predict_proba(X_noseason[1])[:, 1]

months = test["month"].values; uniq = np.unique(months)
def boot_ci(fn):
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(months == mth)[0] for mth in pick])
        try: vals.append(fn(idx))
        except ValueError: pass                       # resample with only one class
    return np.percentile(vals, [2.5, 97.5])

grp_rows = []
for gname, airlines in [("High exposure", HIGH), ("Low exposure", LOW)]:
    sel = np.where(test["airline"].isin(airlines))[0]
    for model in ["LogReg", "RandomForest"]:
        pw, pn = proba[(model, "with season")], proba[(model, "without season")]
        auc_w, auc_n = roc_auc_score(y_te[sel], pw[sel]), roc_auc_score(y_te[sel], pn[sel])
        f1_w = f1_score(y_te[sel], (pw[sel] >= .5).astype(int))
        gmask = test["airline"].isin(airlines).values
        def gain(idx, gmask=gmask, pw=pw, pn=pn):
            ig = idx[gmask[idx]]                       # keep duplicates: this is a proper bootstrap resample
            return roc_auc_score(y_te[ig], pw[ig]) - roc_auc_score(y_te[ig], pn[ig])
        lo, hi = boot_ci(gain)
        grp_rows.append({"group": gname, "airlines": ", ".join(airlines), "model": model, "test_days": len(sel),
                         "bad_rate_test": round(y_te[sel].mean(), 3), "AUC_with_season": round(auc_w, 3), "F1_with_season": round(f1_w, 3),
                         "AUC_without_season": round(auc_n, 3), "season_AUC_gain": round(auc_w - auc_n, 4),
                         "gain_CI95_low": round(lo, 4), "gain_CI95_high": round(hi, 4)})
groups = pd.DataFrame(grp_rows)

# carryover by group (all days since 2023, train-period thresholds)
prev = m[["airline", "Date", "bad"]].copy(); prev["Date"] += pd.Timedelta(days=1); prev = prev.rename(columns={"bad": "prev_bad"})
pairs = m.merge(prev, on=["airline", "Date"])
carry = pairs.groupby("group").apply(lambda g: pd.Series({"P(bad|bad yesterday)": g.loc[g.prev_bad == 1, "bad"].mean(),
                                                          "P(bad|good yesterday)": g.loc[g.prev_bad == 0, "bad"].mean()})).round(3)
groups.to_csv("step6_groups.csv", index=False)
print("A2. Same models, split by exposure group (test period). 'season_AUC_gain' = AUC with season minus AUC without season.\n")
print(groups.to_string(index=False), "\n")
print("Carryover by group:\n", carry, "\n")

# =====================================================================
# PART B: shuffled-label baseline (core airlines, feature set B, step-4 setup)
# =====================================================================
XB = encode(CAT_ALL)
def score(model_fn, ytrain):
    p = model_fn().fit(XB[0], ytrain).predict_proba(XB[1])[:, 1]
    return roc_auc_score(y_te, p), f1_score(y_te, (p >= .5).astype(int))

obs = {"LogReg": score(LR, y_tr), "RandomForest": score(RF, y_tr)}

def null_a(model_fn, n):        # Null A: completely random labels
    return np.array([score(model_fn, rng.permutation(y_tr)) for _ in range(n)])

def null_b(model_fn, n):        # Null B: circular shift of each airline's label series (keeps spells and base rate, breaks alignment)
    out = []
    tr_air = train["airline"].values
    for _ in range(n):
        y = y_tr.copy()
        for a in CORE:
            idx = np.where(tr_air == a)[0]
            y[idx] = np.roll(y_tr[idx], rng.integers(30, len(idx) - 30))
        out.append(score(model_fn, y))
    return np.array(out)

nulls = {("LogReg", "A: random labels"): null_a(LR, N_SHUF_LR),
         ("LogReg", "B: shifted labels (spells kept)"): null_b(LR, N_SHUF_LR),
         ("RandomForest", "A: random labels"): null_a(RF, N_SHUF_RF)}
summ = []
for (model, kind), arr in nulls.items():
    for j, metric in enumerate(["ROC_AUC", "F1"]):
        o = obs[model][j]; v = arr[:, j]
        summ.append({"model": model, "shuffle": kind, "metric": metric, "real_score": round(o, 3), "runs": len(v),
                     "shuffled_mean": round(v.mean(), 3), "shuffled_95th": round(np.percentile(v, 95), 3), "shuffled_max": round(v.max(), 3),
                     "p_value": round((1 + (v >= o).sum()) / (1 + len(v)), 4)})
summ = pd.DataFrame(summ)
summ.to_csv("step6_shuffle_summary.csv", index=False)
print("B. Shuffled-label baseline (real score vs scores from models trained on shuffled labels)\n")
print(summ.to_string(index=False), "\n")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, ((model, kind), arr) in zip(axes, nulls.items()):
    ax.hist(arr[:, 0], bins=np.linspace(0, 1, 41), color="#b5b5b5")
    ax.axvline(obs[model][0], color="#c0392b", lw=2, label=f"real model ({obs[model][0]:.3f})")
    ax.set_title(f"{model} - {kind}", fontsize=9); ax.set_xlabel("test ROC-AUC"); ax.set_xlim(0.0, 1.0); ax.legend(fontsize=8)
axes[0].set_ylabel("number of shuffled runs")
fig.tight_layout(); fig.savefig("step6_shuffle.png", dpi=160); plt.close(fig)
print("Saved: step6_exposure.csv, step6_groups.csv, step6_shuffle_summary.csv, step6_exposure.png, step6_shuffle.png")
