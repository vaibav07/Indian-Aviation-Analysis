"""
Step 4: Can season, day of week, prior-day OTP and passenger load factor
predict whether an airline has a "bad OTP day"?

Input : clean_otp_long.csv  (from step1_2_prepare_data.py, same folder)
Output: step4_results.csv, step4_confusion.png, step4_importance.png + printed tables

Design choices (all explained in the write-up):
  * Chronological split: train on earlier dates, test on the most recent period (no shuffling -> no leakage)
  * Bad-day threshold = bottom BAD_DAY_QUANTILE of each airline's OTP, computed on TRAIN data only
  * Two naive baselines the models must beat: "always good" and "bad today = bad yesterday"
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------- settings you can tune -------------------------
CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]   # full coverage since 2023
BAD_DAY_QUANTILE = 0.20
TEST_START = "2025-09-01"          # everything from here on is the held-out test set
SEED = 42
# --------------------------------------------------------------------------

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df = df[df["airline"].isin(CORE)].sort_values(["airline", "Date"]).reset_index(drop=True)

# Rolling prior performance: mean of the previous 7 observed days (shifted, so today is never included)
df["roll7_prev"] = df.groupby("airline")["otp"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

train_mask = df["Date"] < TEST_START

# Bad-day label with a threshold learned from TRAIN only
thresh = df[train_mask].groupby("airline")["otp"].quantile(BAD_DAY_QUANTILE)
df["thresh"] = df["airline"].map(thresh)
df["bad"] = (df["otp"] < df["thresh"]).astype(int)
df["prev_bad"] = (df["prev_otp"] < df["thresh"]).astype(int)      # used only by the persistence baseline

# Rows with no valid prior day (gaps in the source) cannot be used
before = len(df)
df = df.dropna(subset=["prev_otp", "roll7_prev", "load_factor"]).copy()
print(f"Rows dropped for missing prior-day/lag values: {before - len(df)} of {before}")

train, test = df[df["Date"] < TEST_START], df[df["Date"] >= TEST_START]
print(f"Train: {len(train)} rows ({train.Date.min().date()} -> {train.Date.max().date()}), bad-day rate {train.bad.mean():.1%}")
print(f"Test : {len(test)} rows ({test.Date.min().date()} -> {test.Date.max().date()}), bad-day rate {test.bad.mean():.1%}\n")

CAT = ["airline", "season", "day_of_week"]
FEATURE_SETS = {
    "A: proposal features": CAT + ["prev_otp", "load_factor"],
    "B: + 7-day prior avg":  CAT + ["prev_otp", "load_factor", "roll7_prev"],
}

def build(model, num_cols):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("num", StandardScaler(), num_cols)])
    return Pipeline([("pre", pre), ("model", model)])

def scores(name, y, pred, proba=None):
    return {"model": name,
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "F1": round(f1_score(y, pred, zero_division=0), 3),
            "ROC_AUC": round(roc_auc_score(y, proba), 3) if proba is not None else np.nan}

y_tr, y_te = train["bad"], test["bad"]
rows = [scores("Baseline: always 'good day'", y_te, np.zeros(len(test), dtype=int)),
        scores("Baseline: bad today = bad yesterday", y_te, test["prev_bad"].values)]

fitted = {}
for fs_name, cols in FEATURE_SETS.items():
    num = [c for c in cols if c not in CAT]
    for m_name, model in [("LogReg", LogisticRegression(max_iter=2000, class_weight="balanced")),
                          ("RandomForest", RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                                                  class_weight="balanced", random_state=SEED, n_jobs=-1))]:
        pipe = build(model, num).fit(train[cols], y_tr)
        proba = pipe.predict_proba(test[cols])[:, 1]
        pred = (proba >= 0.5).astype(int)
        label = f"{m_name} [{fs_name}]"
        rows.append(scores(label, y_te, pred, proba))
        fitted[label] = (pipe, cols, pred)

res = pd.DataFrame(rows)
print("Test-set performance on the 'bad day' class:\n", res.to_string(index=False), "\n")
res.to_csv("step4_results.csv", index=False)

# ---------------- Best model: confusion matrix + feature importance ----------------
best_label = res.iloc[2:].sort_values("F1", ascending=False).iloc[0]["model"]
pipe, cols, pred = fitted[best_label]
print("Best model by F1:", best_label)
cm = confusion_matrix(y_te, pred)
print("Confusion matrix (rows = actual good/bad, cols = predicted good/bad):\n", cm, "\n")

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["pred good", "pred bad"]); ax.set_yticks([0, 1], ["actual good", "actual bad"])
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)
ax.set_title("Confusion matrix (test set)", fontsize=10)
fig.tight_layout(); fig.savefig("step4_confusion.png", dpi=160); plt.close(fig)

# Permutation importance works on the raw columns, so it is easy to read (airline, season, ... as whole features)
imp = permutation_importance(pipe, test[cols], y_te, scoring="f1", n_repeats=30, random_state=SEED, n_jobs=-1)
imp_df = pd.DataFrame({"feature": cols, "importance": imp.importances_mean, "sd": imp.importances_std}) \
           .sort_values("importance", ascending=True)
print("Permutation importance (drop in F1 when the feature is scrambled):\n", imp_df.sort_values("importance", ascending=False).round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.barh(imp_df["feature"], imp_df["importance"], xerr=imp_df["sd"], color="#36454F")
ax.set_xlabel("Drop in F1 when feature is shuffled"); ax.set_title(f"Feature importance\n{best_label}", fontsize=10)
fig.tight_layout(); fig.savefig("step4_importance.png", dpi=160); plt.close(fig)
print("\nSaved: step4_results.csv, step4_confusion.png, step4_importance.png")

# ---------------- Ablation: how much does each feature group add? (logistic regression, test set) ----------------
print("\nAblation - adding feature groups one at a time (LogReg, test set):")
steps = [("airline + season + day_of_week", CAT),
         ("+ load_factor", CAT + ["load_factor"]),
         ("+ prev_otp", CAT + ["load_factor", "prev_otp"]),
         ("+ roll7_prev", CAT + ["load_factor", "prev_otp", "roll7_prev"])]
abl = []
for name, cols in steps:
    num = [c for c in cols if c not in CAT]
    p = build(LogisticRegression(max_iter=2000, class_weight="balanced"), num).fit(train[cols], y_tr)
    pr = p.predict_proba(test[cols])[:, 1]
    abl.append({"features": name, "ROC_AUC": round(roc_auc_score(y_te, pr), 3), "F1": round(f1_score(y_te, (pr >= 0.5).astype(int)), 3)})
abl = pd.DataFrame(abl)
print(abl.to_string(index=False))
print("AUC of prev_otp alone (lower prior-day OTP => bad day):", round(roc_auc_score(y_te, -test["prev_otp"]), 3))
abl.to_csv("step4_ablation.csv", index=False)
