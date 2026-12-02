"""
step8b_rolling_eval_v2.py — walk-forward evaluation of the v2 model set (complements step8_rolling_eval.py).

Same protocol as Step 8: quarterly expanding windows from 2024-07-01 to the end of the data; inside every
window the 20th-percentile thresholds, preprocessors and models are recomputed from the training data only.

Adds: extended-feature logistic regression, random forest, PR-AUC, and a paired
Wilcoxon signed-rank test of each model vs the persistence rule across windows.
F1 uses the 0.5 cut-off of the class-balanced models, as in Step 8.

Outputs: step8b_rolling_folds.csv, step8b_rolling_results.csv, step8b_rolling_ci.png
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import otp_common as oc

warnings.filterwarnings("ignore")
START = "2024-07-01"

df = oc.load_long(core_only=True)
NUM = oc.num_features()
F_EXT, F_BASE = oc.CAT + NUM, oc.CAT + oc.NUM_BASE
end = df.Date.max() + pd.Timedelta(days=1)
edges = list(pd.date_range(START, end, freq="QS")) + [end]

rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    tr, te = oc.chrono_split(df, str(lo.date()), test_end=hi)
    if len(te) < 40:
        continue
    thr = oc.train_thresholds(tr)
    tr["y"], te["y"] = oc.label(tr, thr), oc.label(te, thr)
    if te.y.nunique() < 2:
        continue
    window = f"{lo:%Y-%m}..{(hi - pd.Timedelta(days=1)):%Y-%m}"
    specs = {"LogReg_base": (oc.make_lr(oc.NUM_BASE), F_BASE), "LogReg_ext": (oc.make_lr(NUM), F_EXT),
             "RandomForest_ext": (oc.make_rf(NUM), F_EXT)}
    for name, (est, feats) in specs.items():
        p = est.fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]
        rows.append({"window": window, "model": name, "n_test": len(te), "bad_rate": te.y.mean(),
                     "F1": f1_score(te.y, (p >= 0.5).astype(int)), "ROC_AUC": roc_auc_score(te.y, p),
                     "PR_AUC": average_precision_score(te.y, p)})
    pp = oc.persistence_pred(te, thr)
    ps = (te.airline.map(thr) - te.prev_otp).fillna(-99)
    rows.append({"window": window, "model": "Persistence (bad yesterday)", "n_test": len(te), "bad_rate": te.y.mean(),
                 "F1": f1_score(te.y, pp), "ROC_AUC": roc_auc_score(te.y, ps), "PR_AUC": average_precision_score(te.y, ps)})
    print(f"{window}: done ({len(te)} test rows, bad rate {te.y.mean():.2f})")

folds = pd.DataFrame(rows)
folds.to_csv("step8b_rolling_folds.csv", index=False)

pers = folds[folds.model.str.startswith("Persistence")].set_index("window")
out = []
for m, g in folds.groupby("model", sort=False):
    r = {"model": m, "n_windows": len(g)}
    for met in ["F1", "ROC_AUC", "PR_AUC"]:
        v = g[met].values
        se = v.std(ddof=1) / np.sqrt(len(v))
        r.update({f"{met}_mean": v.mean(), f"{met}_min": v.min(), f"{met}_max": v.max(),
                  f"{met}_CI_low": v.mean() - 1.96 * se, f"{met}_CI_high": v.mean() + 1.96 * se})
        if not m.startswith("Persistence"):
            d = g.set_index("window")[met] - pers[met]
            r[f"{met}_wins_vs_persistence"] = f"{int((d > 0).sum())}/{len(d)}"
            try:
                r[f"{met}_wilcoxon_p_vs_persistence"] = wilcoxon(d.values).pvalue
            except ValueError:
                r[f"{met}_wilcoxon_p_vs_persistence"] = np.nan
    out.append(r)
res = pd.DataFrame(out).sort_values("PR_AUC_mean", ascending=False)
res.to_csv("step8b_rolling_results.csv", index=False)
print(res[["model", "F1_mean", "ROC_AUC_mean", "PR_AUC_mean", "PR_AUC_wins_vs_persistence",
           "PR_AUC_wilcoxon_p_vs_persistence"]].round(3).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, met in zip(axes, ["F1", "ROC_AUC", "PR_AUC"]):
    r = res.iloc[::-1]
    ax.errorbar(r[f"{met}_mean"], range(len(r)),
                xerr=[r[f"{met}_mean"] - r[f"{met}_CI_low"], r[f"{met}_CI_high"] - r[f"{met}_mean"]],
                fmt="o", capsize=4)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r.model, fontsize=8)
    ax.set_title(f"{met}: mean across {res.n_windows.max()} quarterly windows (95% CI)", fontsize=9)
    ax.grid(axis="x", ls="--", alpha=.4)
plt.tight_layout()
plt.savefig("step8b_rolling_ci.png", dpi=150)
print("Saved step8b_rolling_* outputs.")
