import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CORE = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
TEST_START = "2025-09-01"
SEED = 42
NN_SEEDS = [1, 2, 3, 4, 5]

df = pd.read_csv("clean_otp_long.csv", parse_dates=["Date"])
df = df[df["airline"].isin(CORE)].sort_values(["airline", "Date"]).reset_index(drop=True)
df["roll7_prev"] = df.groupby("airline")["otp"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())

train_mask = df["Date"] < TEST_START
thresh = df[train_mask].groupby("airline")["otp"].quantile(0.20)
df["thresh"] = df["airline"].map(thresh)
df["bad"] = (df["otp"] < df["thresh"]).astype(int)
df["prev_bad"] = (df["prev_otp"] < df["thresh"]).astype(int)
df = df.dropna(subset=["prev_otp", "roll7_prev", "load_factor"]).copy()

train = df[df["Date"] < TEST_START]
test = df[df["Date"] >= TEST_START]
y_tr = train["bad"].values
y_te = test["bad"].values
print(f"Train {len(train)} rows | Test {len(test)} rows | test bad-day rate {y_te.mean():.1%}\n")

CAT = ["airline", "season", "day_of_week"]
NUM = ["prev_otp", "load_factor", "roll7_prev"]
FEATS = CAT + NUM

def make_prep():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM)
    ], sparse_threshold=0)

def get_metrics(name, y_true, y_pred, y_prob=None):
    auc = round(roc_auc_score(y_true, y_prob), 3) if y_prob is not None else np.nan
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 3),
        "F1": round(f1_score(y_true, y_pred, zero_division=0), 3),
        "ROC_AUC": auc,
    }

prep = make_prep().fit(train[FEATS])
Xtr = prep.transform(train[FEATS])
Xte = prep.transform(test[FEATS])
feat_names = prep.get_feature_names_out()

pca_full = PCA(random_state=SEED).fit(Xtr)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
print(f"Encoded features: {Xtr.shape[1]}")
print(f"PC1: {pca_full.explained_variance_ratio_[0]:.1%} | PC2: {pca_full.explained_variance_ratio_[1]:.1%} | Top 2: {cum_var[1]:.1%}")
print(f"Components for 90% variance: {int(np.searchsorted(cum_var, 0.90) + 1)}\n")

pca2 = PCA(n_components=2, random_state=SEED).fit(Xtr)
loadings = pd.DataFrame(pca2.components_.T, index=feat_names, columns=["PC1", "PC2"])
for pc in ["PC1", "PC2"]:
    order = loadings[pc].abs().sort_values(ascending=False).index
    print(f"Top contributors to {pc}:")
    print(loadings[pc].reindex(order).head(5).round(2).to_string())
    print()

fig, ax = plt.subplots(figsize=(6.5, 3.8))
k = min(15, len(cum_var))
ax.bar(range(1, k + 1), pca_full.explained_variance_ratio_[:k] * 100, color="steelblue", label="each component")
ax.plot(range(1, k + 1), cum_var[:k] * 100, color="orange", marker="o", label="cumulative")
ax.set_xlabel("principal component")
ax.set_ylabel("% variance explained")
ax.set_title("PCA explained variance", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig("step7_pca_variance.png", dpi=160)
plt.close(fig)

Z = pca2.transform(Xte)
fig, ax = plt.subplots(figsize=(6, 4.4))
ax.scatter(Z[y_te == 0, 0], Z[y_te == 0, 1], s=8, alpha=0.35, color="grey", label="good day")
ax.scatter(Z[y_te == 1, 0], Z[y_te == 1, 1], s=10, alpha=0.7, color="red", label="bad day")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Test days on first 2 principal components", fontsize=10)
ax.legend()
fig.tight_layout()
fig.savefig("step7_pca_scatter.png", dpi=160)
plt.close(fig)

rows = [get_metrics("Baseline: bad today = bad yesterday", y_te, test["prev_bad"].values)]

lr_all = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, y_tr)
rf_all = RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED).fit(Xtr, y_tr)

configs = [
    ("LogReg, all features", LogisticRegression(max_iter=2000, class_weight="balanced"), False),
    ("LogReg, PCA 2 components", LogisticRegression(max_iter=2000, class_weight="balanced"), True),
    ("RandomForest, all features", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED), False),
    ("RandomForest, PCA 2 components", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced", random_state=SEED), True),
]

for label, model, use_pca in configs:
    steps = [("prep", make_prep())]
    if use_pca:
        steps.append(("pca", PCA(n_components=2, random_state=SEED)))
    steps.append(("model", model))
    pipe = Pipeline(steps).fit(train[FEATS], y_tr)
    proba = pipe.predict_proba(test[FEATS])[:, 1]
    rows.append(get_metrics(label, y_te, (proba >= 0.5).astype(int), proba))

def oversample(X, y, seed):
    rng = np.random.default_rng(seed)
    bad_idx = np.where(y == 1)[0]
    good_idx = np.where(y == 0)[0]
    picked = np.concatenate([good_idx, rng.choice(bad_idx, size=len(good_idx), replace=True)])
    return X[picked], y[picked]

def train_mlp(X, y, hidden, alpha, seed):
    Xb, yb = oversample(X, y, seed)
    clf = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", alpha=alpha, max_iter=300, random_state=seed)
    return clf.fit(Xb, yb)

val_start = train["Date"].max() - pd.Timedelta(days=180)
tr_sub = train[train["Date"] < val_start]
val = train[train["Date"] >= val_start]

prep_sub = make_prep().fit(tr_sub[FEATS])
Xs = prep_sub.transform(tr_sub[FEATS])
Xv = prep_sub.transform(val[FEATS])

tuning = []
for hidden in [(8,), (16, 8), (32, 16)]:
    for alpha in [1e-3, 1e-2, 1e-1, 1.0]:
        aucs = []
        for s in (1, 2, 3):
            clf = train_mlp(Xs, tr_sub["bad"].values, hidden, alpha, s)
            aucs.append(roc_auc_score(val["bad"], clf.predict_proba(Xv)[:, 1]))
        tuning.append({"hidden_layers": hidden, "alpha": alpha, "validation_AUC": round(float(np.mean(aucs)), 3)})

tuning_df = pd.DataFrame(tuning).sort_values("validation_AUC", ascending=False)
print("MLP validation tuning:")
print(tuning_df.head(5).to_string(index=False))
print()

best_h = tuning_df.iloc[0]["hidden_layers"]
best_a = tuning_df.iloc[0]["alpha"]

nn_rows = []
mlps = []
for s in NN_SEEDS:
    clf = train_mlp(Xtr, y_tr, best_h, best_a, s)
    mlps.append(clf)
    proba = clf.predict_proba(Xte)[:, 1]
    nn_rows.append(get_metrics("nn", y_te, (proba >= 0.5).astype(int), proba))

nn_df = pd.DataFrame(nn_rows).drop(columns=["model"])
mean_scores = nn_df.mean().round(3).to_dict()
rows.append({"model": f"Neural network (MLP {best_h}, alpha={best_a}), mean of {len(NN_SEEDS)} runs", **mean_scores})
print("MLP F1 across 5 runs:", nn_df["F1"].round(3).tolist(), f"(sd {nn_df['F1'].std():.3f})\n")

res = pd.DataFrame(rows)
print("Test-set results:")
print(res.to_string(index=False))
res.to_csv("step7_results.csv", index=False)

decay_rows = []
for k in range(1, 8):
    fut = df[["airline", "Date", "bad"]].copy()
    fut["Date"] = fut["Date"] - pd.Timedelta(days=k)
    fut = fut.rename(columns={"bad": "bad_future"})
    merged = df.merge(fut, on=["airline", "Date"], how="inner")
    merged = merged[merged["bad"] == 1]
    for airline, g in merged.groupby("airline"):
        decay_rows.append({"airline": airline, "lag_days": k, "prob": float(g["bad_future"].mean())})

bundle = {
    "prep": prep,
    "pca2": pca2,
    "lr": lr_all,
    "rf": rf_all,
    "mlps": mlps,
    "thresh": thresh.to_dict(),
    "baselines": train.groupby("airline")["otp"].median().to_dict(),
    "Z_test": Z,
    "y_test": y_te,
    "X_test": Xte,
    "test_df": test[["Date", "airline", "season", "day_of_week", "otp", "prev_otp", "roll7_prev", "load_factor", "bad"]].reset_index(drop=True),
    "decay_df": pd.DataFrame(decay_rows),
}
joblib.dump(bundle, "model_bundle.joblib")
print("\nSaved model_bundle.joblib")