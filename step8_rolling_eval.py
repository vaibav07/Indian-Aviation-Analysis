import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
CAT = ["airline", "season", "day_of_week"]
NUM = ["prev_otp", "load_factor", "roll7_prev"]
FEATS = CAT + NUM
SEED = 42

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df = df[df["airline"].isin(CORE)].sort_values(["airline", "Date"]).reset_index(drop=True)
df["roll7_prev"] = df.groupby("airline")["otp"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
df = df.dropna(subset=["prev_otp", "roll7_prev", "load_factor"]).copy()

def make_prep():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM),
    ], sparse_threshold=0)

def oversample(X, y, seed):
    rng = np.random.default_rng(seed)
    bad_idx = np.where(y == 1)[0]
    good_idx = np.where(y == 0)[0]
    picked = np.concatenate([good_idx, rng.choice(bad_idx, size=len(good_idx), replace=True)])
    return X[picked], y[picked]

def score_fold(window_label, model_name, y_true, y_pred, y_prob=None):
    auc = roc_auc_score(y_true, y_prob) if (y_prob is not None and len(np.unique(y_true)) > 1) else np.nan
    return {
        "window": window_label,
        "model": model_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": auc,
    }

cutoffs = pd.date_range(start="2024-07-01", end=df["Date"].max() + pd.Timedelta(days=1), freq="3MS")
fold_rows = []

for i in range(len(cutoffs) - 1):
    w_start = cutoffs[i]
    w_end = cutoffs[i + 1]
    train = df[df["Date"] < w_start].copy()
    test = df[(df["Date"] >= w_start) & (df["Date"] < w_end)].copy()
    if len(test) < 50:
        continue

    thresh = train.groupby("airline")["otp"].quantile(0.20)
    train["bad"] = (train["otp"] < train["airline"].map(thresh)).astype(int)
    test["bad"] = (test["otp"] < test["airline"].map(thresh)).astype(int)
    test["prev_bad"] = (test["prev_otp"] < test["airline"].map(thresh)).astype(int)

    y_tr = train["bad"].values
    y_te = test["bad"].values
    label = f"{w_start.strftime('%Y-%m')} to {(w_end - pd.Timedelta(days=1)).strftime('%Y-%m')}"

    fold_rows.append(score_fold(label, "Baseline: bad yesterday", y_te, test["prev_bad"].values))

    models = [
        ("Logistic Regression", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ("Random Forest", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED)),
    ]
    for name, clf in models:
        pipe = Pipeline([("prep", make_prep()), ("model", clf)]).fit(train[FEATS], y_tr)
        proba = pipe.predict_proba(test[FEATS])[:, 1]
        fold_rows.append(score_fold(label, name, y_te, (proba >= 0.5).astype(int), proba))

    prep = make_prep().fit(train[FEATS])
    Xtr = prep.transform(train[FEATS])
    Xte = prep.transform(test[FEATS])
    nn_probs = []
    for s in (1, 2, 3):
        Xb, yb = oversample(Xtr, y_tr, s)
        mlp = MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", alpha=0.1, max_iter=300, random_state=s).fit(Xb, yb)
        nn_probs.append(mlp.predict_proba(Xte)[:, 1])
    mean_nn_prob = np.mean(nn_probs, axis=0)
    fold_rows.append(score_fold(label, "MLP Neural Network", y_te, (mean_nn_prob >= 0.5).astype(int), mean_nn_prob))

folds_df = pd.DataFrame(fold_rows)
folds_df.to_csv("step8_rolling_folds.csv", index=False)

model_order = ["Baseline: bad yesterday", "Logistic Regression", "Random Forest", "MLP Neural Network"]
summary_rows = []
for name in model_order:
    g = folds_df[folds_df["model"] == name]
    n = len(g)
    f1_mean = g["F1"].mean()
    f1_se = g["F1"].std(ddof=1) / np.sqrt(n)
    auc_mean = g["ROC_AUC"].mean()
    auc_se = g["ROC_AUC"].std(ddof=1) / np.sqrt(n) if g["ROC_AUC"].notna().sum() > 1 else np.nan
    summary_rows.append({
        "model": name,
        "windows": n,
        "F1_mean": round(f1_mean, 3),
        "F1_CI95": f"[{max(0, f1_mean - 1.96 * f1_se):.3f}, {min(1, f1_mean + 1.96 * f1_se):.3f}]",
        "F1_range": f"{g['F1'].min():.3f}-{g['F1'].max():.3f}",
        "AUC_mean": round(auc_mean, 3) if pd.notna(auc_mean) else np.nan,
        "AUC_CI95": f"[{max(0, auc_mean - 1.96 * auc_se):.3f}, {min(1, auc_mean + 1.96 * auc_se):.3f}]" if pd.notna(auc_mean) else "n/a",
        "precision_mean": round(g["precision"].mean(), 3),
        "recall_mean": round(g["recall"].mean(), 3),
        "f1_low": max(0, f1_mean - 1.96 * f1_se),
        "f1_high": min(1, f1_mean + 1.96 * f1_se),
    })

summary_df = pd.DataFrame(summary_rows)
display_cols = ["model", "windows", "F1_mean", "F1_CI95", "F1_range", "AUC_mean", "AUC_CI95", "precision_mean", "recall_mean"]
print(f"Walk-forward evaluation across {summary_df['windows'].iloc[0]} quarterly windows:\n")
print(summary_df[display_cols].to_string(index=False))
summary_df[display_cols].to_csv("step8_rolling_results.csv", index=False)

fig, ax = plt.subplots(figsize=(7.5, 3.8))
y_pos = np.arange(len(summary_df))
means = summary_df["F1_mean"].values
err_low = means - summary_df["f1_low"].values
err_high = summary_df["f1_high"].values - means
ax.errorbar(means, y_pos, xerr=[err_low, err_high], fmt="o", color="steelblue", ecolor="black", elinewidth=1.5, capsize=4)
ax.set_yticks(y_pos)
ax.set_yticklabels(summary_df["model"])
ax.invert_yaxis()
ax.set_xlabel("Mean F1 Score (with 95% Confidence Interval)")
ax.set_title("Walk-Forward Rolling Evaluation Across Quarterly Windows")
ax.grid(axis="x", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig("step8_rolling_ci.png", dpi=160)
plt.close(fig)