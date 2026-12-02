"""
step10_advanced_models.py — calibrated logistic regression and random forest, quantile OTP forecaster,
evaluation, airline x season interaction model, partial dependence, PCA map, and the app bundle.

Leakage rules: train < TEST_START, test >= TEST_START, thresholds = train-only 20th percentile per airline,
every encoder/scaler/PCA/calibrator fitted on training data only. Calibration uses out-of-fold predictions
from the last CAL_DAYS days of the training window; the test set is touched only for final scoring.

Outputs
  step10_results.csv            per-model test metrics (ROC-AUC, PR-AUC, Brier raw/calibrated, F1, skill)
  step10_auc_bootstrap.csv      paired date-bootstrap CI of AUC difference vs base logistic regression
  step10_interaction_or.csv     airline x season odds ratios (vs summer) + likelihood-ratio test
  step10_quantile_eval.csv      pinball loss and interval coverage of the OTP quantile forecaster
  step10_empirical_decay.csv    P(bad_{t+k} | bad_t), k = 1..7 (gap-safe), per airline and pooled
  step10_test_predictions.csv   row-level test predictions for every model
  step10_reliability.png, step10_pr_curves.png, step10_interaction_forest.png, step10_pdp_ice.png
  model_bundle_v2.joblib        everything app.py needs
"""
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)

import otp_common as oc

warnings.filterwarnings("ignore")
rng = np.random.default_rng(oc.RANDOM_STATE)
N_BOOT = 1000

df = oc.load_long(core_only=True)
NUM = oc.num_features(extended=True)
FEATS = oc.CAT + NUM
FEATS_BASE = oc.CAT + oc.NUM_BASE
print(f"Rows: {len(df)} | features: {FEATS}")

train, test = oc.chrono_split(df)
thr = oc.train_thresholds(train)
train["y"], test["y"] = oc.label(train, thr), oc.label(test, thr)
print(f"train {train.Date.min().date()}..{train.Date.max().date()} ({len(train)}) | calibration year = last "
      f"{oc.CAL_DAYS} days of train, {oc.CAL_FOLDS} expanding-window folds | "
      f"test {test.Date.min().date()}..{test.Date.max().date()} ({len(test)})")
print("Train-only bad-day thresholds:", {k: round(v, 1) for k, v in thr.items()})
print(f"Test bad-day rate: {test.y.mean():.3f}")

pers_pred = oc.persistence_pred(test, thr)
pers_score = (test["airline"].map(thr) - test["prev_otp"]).fillna(-99).values
f1_pers = f1_score(test.y, pers_pred)


specs = {"LogReg_base": (oc.make_lr(oc.NUM_BASE), FEATS_BASE)}
for name, fac in oc.model_factories(NUM).items():
    specs[name] = (fac(), FEATS)

models, val_thr, rows, probs = {}, {}, [], {}
cal_mask = train["Date"] > train["Date"].max() - pd.Timedelta(days=oc.CAL_DAYS)
for name, (est, feats) in specs.items():
    make = (lambda e=est: clone(e))
    oof_idx, oof_p = oc.time_series_oof(make, train, feats)
    y_oof = train.loc[oof_idx, "y"].values
    est.fit(train[feats], train.y)
    cm = oc.CalibratedModel(est, method="sigmoid").fit_calibration_from_probs(oof_p, y_oof)
    models[name] = (cm, feats)
    q_oof = cm.cal_.predict_proba(np.log(np.clip(oof_p, 1e-6, 1 - 1e-6) / (1 - np.clip(oof_p, 1e-6, 1 - 1e-6)))
                                  .reshape(-1, 1))[:, 1]
    t_opt = oc.best_f1_threshold(y_oof, q_oof)
    val_thr[name] = t_opt
    p_raw = cm.raw_proba(test[feats])
    p = cm.predict_proba(test[feats])[:, 1]
    probs[name] = p
    pred = (p >= t_opt).astype(int)
    f1 = f1_score(test.y, pred)
    rows.append({"model": name, "n_features": len(feats),
                 "ROC_AUC": roc_auc_score(test.y, p), "PR_AUC": average_precision_score(test.y, p),
                 "Brier_raw": brier_score_loss(test.y, p_raw), "Brier_calibrated": brier_score_loss(test.y, p),
                 "mean_raw_prob": p_raw.mean(), "mean_cal_prob": p.mean(),
                 "alert_threshold(cal)": t_opt, "Precision": precision_score(test.y, pred, zero_division=0),
                 "Recall": recall_score(test.y, pred), "F1": f1,
                 "F1_best_possible(oracle)": max(f1_score(test.y, (p >= x).astype(int)) for x in np.linspace(.05, .9, 86)),
                 "F1_skill_vs_persistence": (f1 - f1_pers) / (1 - f1_pers)})
    print(f"  {name:15s} AUC={rows[-1]['ROC_AUC']:.3f}  PR-AUC={rows[-1]['PR_AUC']:.3f}  "
          f"Brier raw->cal {rows[-1]['Brier_raw']:.3f}->{rows[-1]['Brier_calibrated']:.3f}  F1={f1:.3f} (thr {t_opt:.2f})")

rows.append({"model": "Persistence (bad yesterday)", "ROC_AUC": roc_auc_score(test.y, pers_score),
             "PR_AUC": average_precision_score(test.y, pers_score),
             "Precision": precision_score(test.y, pers_pred), "Recall": recall_score(test.y, pers_pred),
             "F1": f1_pers, "F1_skill_vs_persistence": 0.0})
rows.append({"model": "Always good day", "ROC_AUC": 0.5, "PR_AUC": test.y.mean(),
             "Brier_calibrated": brier_score_loss(test.y, np.full(len(test), train.y.mean())),
             "Precision": 0.0, "Recall": 0.0, "F1": 0.0})

print("Fitting quantile OTP forecaster (HGB, monotonic) ...")
qmodels = {q: oc.make_hgb(NUM, quantile=q).fit(train[FEATS], train.otp) for q in oc.QUANTILES}
q_shift = {}
for q in oc.QUANTILES:
    i_, pr_ = oc.time_series_oof(lambda q=q: oc.make_hgb(NUM, quantile=q), train, FEATS,
                                 target="otp", predict="value")
    q_shift[q] = float(np.quantile(train.loc[i_, "otp"].values - pr_, q))
qmodels = oc.ShiftedQuantiles(qmodels, q_shift)
print("  quantile shifts (pp):", {q: round(v, 2) for q, v in q_shift.items()})
Qt = oc.predict_quantiles(qmodels, test[FEATS])
qs = np.array(oc.QUANTILES)
qeval = []
for j, q in enumerate(oc.QUANTILES):
    e = test.otp.values - Qt[:, j]
    qeval.append({"quantile": q, "pinball_loss": np.mean(np.maximum(q * e, (q - 1) * e)),
                  "empirical_share_below": np.mean(test.otp.values <= Qt[:, j])})
qeval = pd.DataFrame(qeval)
cov80 = np.mean((test.otp.values >= Qt[:, 1]) & (test.otp.values <= Qt[:, -2]))
cov90 = np.mean((test.otp.values >= Qt[:, 0]) & (test.otp.values <= Qt[:, -1]))
qeval["coverage_80pct_interval"] = cov80
qeval["coverage_90pct_interval"] = cov90
qeval.to_csv("step10_quantile_eval.csv", index=False)
print(f"  OTP interval coverage on test: 80% band -> {cov80:.2%}, 90% band -> {cov90:.2%}")


def p_bad_from_quantiles(Q, thr_vals):
    return np.array([np.interp(t, Q[i], qs, left=0.025, right=0.975) for i, t in enumerate(thr_vals)])


p_q = p_bad_from_quantiles(Qt, test.airline.map(thr).values)
probs["QuantileGBM_cdf"] = p_q
rows.append({"model": "QuantileGBM_cdf", "n_features": len(FEATS), "ROC_AUC": roc_auc_score(test.y, p_q),
             "PR_AUC": average_precision_score(test.y, p_q), "Brier_calibrated": brier_score_loss(test.y, p_q),
             "mean_cal_prob": p_q.mean()})

res = pd.DataFrame(rows)
res.to_csv("step10_results.csv", index=False)
print(res[["model", "ROC_AUC", "PR_AUC", "Brier_calibrated", "F1", "F1_skill_vs_persistence"]].round(3)
      .to_string(index=False))

dates = test.Date.values
udates = np.unique(dates)
idx_by_date = {d: np.where(dates == d)[0] for d in udates}
probs_boot = dict(probs, Persistence_score=pers_score)
boot = {m: [] for m in probs_boot if m != "LogReg_base"}
yv = test.y.values
for _ in range(N_BOOT):
    pick = np.concatenate([idx_by_date[d] for d in rng.choice(udates, size=len(udates), replace=True)])
    if yv[pick].min() == yv[pick].max():
        continue
    base = roc_auc_score(yv[pick], probs["LogReg_base"][pick])
    for m in boot:
        boot[m].append(roc_auc_score(yv[pick], probs_boot[m][pick]) - base)
bt = pd.DataFrame([{"model": m, "delta_AUC_vs_LogReg_base": np.mean(v), "CI_low": np.percentile(v, 2.5),
                    "CI_high": np.percentile(v, 97.5), "P(delta<=0)": np.mean(np.array(v) <= 0)}
                   for m, v in boot.items()])
bt.to_csv("step10_auc_bootstrap.csv", index=False)
print(bt.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
bins = np.linspace(0, 1, 11)
for name in models:
    cm, feats = models[name]
    for ax, p, ttl in [(axes[0], cm.raw_proba(test[feats]), "Raw (class-balanced) probabilities"),
                       (axes[1], probs[name], "After Platt calibration (out-of-fold calibration year)")]:
        b = np.clip(np.digitize(p, bins) - 1, 0, 9)
        dd = pd.DataFrame({"b": b, "p": p, "y": yv}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        dd = dd[dd.n >= 10]
        ax.plot(dd.p, dd.y, marker="o", label=name)
        ax.set_title(ttl)
for ax in axes:
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Predicted probability of bad day")
    ax.set_ylabel("Observed bad-day frequency")
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("step10_reliability.png", dpi=150)
plt.close()

plt.figure(figsize=(7, 5))
for name, p in probs.items():
    pr, rc, _ = precision_recall_curve(yv, p)
    plt.plot(rc, pr, label=f"{name} (AP={average_precision_score(yv, p):.2f})")
pr, rc, _ = precision_recall_curve(yv, pers_score)
plt.plot(rc, pr, "k:", label=f"Persistence score (AP={average_precision_score(yv, pers_score):.2f})")
plt.axhline(yv.mean(), color="grey", ls="--", label=f"Base rate {yv.mean():.2f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-recall on held-out test set")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig("step10_pr_curves.png", dpi=150)
plt.close()

print("Airline x season interaction model (statsmodels) ...")
import statsmodels.formula.api as smf
from scipy import stats

d_all = df.dropna(subset=["load_factor"]).copy()
d_all["bad"] = d_all["bad_day_full"]
f_add = "bad ~ C(airline, Treatment('Indigo')) + C(season, Treatment('summer')) + load_factor + C(day_of_week)"
f_int = "bad ~ C(airline, Treatment('Indigo')) * C(season, Treatment('summer')) + load_factor + C(day_of_week)"
m_add = smf.logit(f_add, d_all).fit(disp=0)
m_int = smf.logit(f_int, d_all).fit(disp=0)
lr_stat = 2 * (m_int.llf - m_add.llf)
lr_df = m_int.df_model - m_add.df_model
lr_p = stats.chi2.sf(lr_stat, lr_df)
print(f"  LR test (do seasonal effects differ by airline?): chi2={lr_stat:.1f}, df={lr_df:.0f}, p={lr_p:.2e}")

names = list(m_int.params.index)
or_rows = []
for a in oc.CORE_AIRLINES:
    for s in ["winter_fog", "monsoon", "post_monsoon"]:
        c = np.zeros(len(names))
        main = f"C(season, Treatment('summer'))[T.{s}]"
        c[names.index(main)] = 1
        if a != "Indigo":
            inter = f"C(airline, Treatment('Indigo'))[T.{a}]:C(season, Treatment('summer'))[T.{s}]"
            c[names.index(inter)] = 1
        t = m_int.t_test(c)
        est, se = float(np.squeeze(t.effect)), float(np.squeeze(t.sd))
        or_rows.append({"airline": a, "season_vs_summer": s, "odds_ratio": np.exp(est),
                        "CI_low": np.exp(est - 1.96 * se), "CI_high": np.exp(est + 1.96 * se),
                        "p_value": float(np.squeeze(t.pvalue))})
orr = pd.DataFrame(or_rows)
orr["LR_test_chi2"], orr["LR_test_df"], orr["LR_test_p"] = lr_stat, lr_df, lr_p
orr.to_csv("step10_interaction_or.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 6))
ypos = np.arange(len(orr))[::-1]
colors = {"winter_fog": "#3b6fb6", "monsoon": "#2a9d8f", "post_monsoon": "#e9a23b"}
for i, r in orr.iterrows():
    ax.errorbar(r.odds_ratio, ypos[i], xerr=[[r.odds_ratio - r.CI_low], [r.CI_high - r.odds_ratio]],
                fmt="o", color=colors[r.season_vs_summer])
ax.set_yticks(ypos)
ax.set_yticklabels([f"{r.airline} | {r.season_vs_summer}" for r in orr.itertuples()], fontsize=8)
ax.axvline(1, color="k", ls="--")
ax.set_xscale("log")
ax.set_xlabel("Odds ratio of a bad day vs the same airline in summer (log scale, 95% CI)")
ax.set_title(f"Seasonal exposure by airline — interaction LR test p = {lr_p:.1e}")
plt.tight_layout()
plt.savefig("step10_interaction_forest.png", dpi=150)
plt.close()

rf_cm, _ = models["RandomForest"]
pdp_feats = [f for f in ["prev_otp", "roll7_prev", "industry_prev_otp", "load_factor", "lf_change"] if f in NUM]
fig, ax = plt.subplots(1, len(pdp_feats), figsize=(4 * len(pdp_feats), 4))
PartialDependenceDisplay.from_estimator(rf_cm.base, test[FEATS].reset_index(drop=True), pdp_feats, kind="both",
                                        subsample=150, random_state=0, ax=ax,
                                        pd_line_kw={"color": "crimson", "lw": 3}, ice_lines_kw={"alpha": 0.15})
fig.suptitle("Random forest: partial dependence + ICE on test set (raw scale)")
plt.tight_layout()
plt.savefig("step10_pdp_ice.png", dpi=150)
plt.close()

dec = []
lab = df[["Date", "airline", "bad_day_full"]]
for k in range(1, 8):
    fut = lab.copy()
    fut["Date"] = fut["Date"] - pd.Timedelta(days=k)
    j = lab.merge(fut, on=["Date", "airline"], suffixes=("", "_k"))
    for a, g in list(j.groupby("airline")) + [("All core", j)]:
        b = g[g.bad_day_full == 1]
        dec.append({"airline": a, "k": k, "p_bad_k_given_bad": b.bad_day_full_k.mean(), "n": len(b)})
dec = pd.DataFrame(dec)
dec.to_csv("step10_empirical_decay.csv", index=False)

pre = oc.make_pre(NUM).fit(train[FEATS])
Ztr = pre.transform(train[FEATS])
Zte = pre.transform(test[FEATS])
pca = PCA(n_components=2, random_state=0).fit(Ztr)

train_feats = train.copy()
train_feats["gap_prev_roll"] = train_feats.prev_otp - train_feats.roll7_prev
defaults = {}
for a, g in train_feats.groupby("airline"):
    defaults[a] = {
        "median_otp": float(g.otp.median()),
        "bad_threshold": float(thr[a]),
        "prev_otp": float(g.prev_otp.median()), "roll7_prev": float(g.roll7_prev.median()),
        "load_factor": float(g.load_factor.median()), "industry_prev_otp": float(g.industry_prev_otp.median()),
        "lf_change": 0.0,
        "gap_lo": float(g.gap_prev_roll.quantile(0.01)), "gap_hi": float(g.gap_prev_roll.quantile(0.99)),
        "lf_min": float(g.load_factor.min()), "lf_max": float(g.load_factor.max()),
        "otp_min": float(g.otp.min()),
    }
reference_row = {f: float(train[f].median()) for f in NUM}
reference_row.update({c: train[c].mode()[0] for c in oc.CAT})

out = test[["Date", "airline", "otp", "y"] + [c for c in FEATS if c not in ("airline",)]].copy()
out["persistence_pred"] = pers_pred
for m, p in probs.items():
    out[f"p_{m}"] = p
out["q10"], out["q50"], out["q90"] = Qt[:, 1], Qt[:, 5], Qt[:, -2]
P2 = pca.transform(Zte)
out["PC1"], out["PC2"] = P2[:, 0], P2[:, 1]
out.to_csv("step10_test_predictions.csv", index=False)

bundle = {
    "version": 2, "feats": FEATS, "num": NUM, "cat": oc.CAT, "feats_base": FEATS_BASE,
    "models": models, "alert_thresholds": val_thr, "thresholds": thr, "defaults": defaults,
    "reference_row": reference_row, "qmodels": qmodels, "quantiles": oc.QUANTILES,
    "pca": pca, "pre": pre,
    "test_df": out, "results": res, "interaction": orr, "empirical_decay": dec,
    "base_rate_train": float(train.y.mean()), "test_start": oc.TEST_START,
    "pca_var": pca.explained_variance_ratio_.tolist(),
}
joblib.dump(bundle, "model_bundle_v2.joblib", compress=3)
print("Saved model_bundle_v2.joblib and step10_* outputs.")
