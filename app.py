"""
Airline OTP Disruption & Risk Simulator — v2
Run:  .\\.venv\\Scripts\\python.exe -m streamlit run app.py

Needs model_bundle_v2.joblib (step10). Optional extras are picked up when present:
step9_* (null tests), step8_* and step8b_* (walk-forward).
"""
from datetime import date, timedelta
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

import otp_common as oc

st.set_page_config(page_title="Airline OTP Disruption Simulator", layout="wide")

INK, TERRA, SAGE, MUTED, CORAL, GOLD, OLIVE = "#2B2622", "#B85042", "#8FAE9B", "#8A7F76", "#E7A77F", "#D9A441", "#5F8A6E"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#D9CFC2", "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#EFE8DE", "grid.linewidth": 0.8,
    "xtick.color": "#5B514A", "ytick.color": "#5B514A", "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
    "text.color": INK, "font.family": "DejaVu Sans", "font.size": 10.5,
    "legend.frameon": False, "legend.fontsize": 9, "figure.dpi": 110,
})

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
.stApp {
    background:
        radial-gradient(1100px 520px at 0% -8%, #F4E4D6 0%, rgba(244,228,214,0) 60%),
        radial-gradient(900px 480px at 105% 0%, #E2EADF 0%, rgba(226,234,223,0) 58%),
        linear-gradient(180deg, #FBF8F3 0%, #F6F0E7 100%);
    font-family: Inter, 'Segoe UI', system-ui, sans-serif;
    color: #2B2622;
}
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { padding-top: 2.4rem; padding-bottom: 3.5rem; max-width: 1420px; }
h1, h2, h3 { font-family: Fraunces, Georgia, serif !important; color: #2B2622 !important; letter-spacing: -0.3px; }
h1 { font-size: 2.7rem !important; font-weight: 700 !important; margin-bottom: 0.1rem !important; }
h2 { font-size: 1.55rem !important; font-weight: 600 !important; }
h3 { font-size: 1.25rem !important; font-weight: 600 !important; }
div[data-testid="stCaptionContainer"], .stCaption { color: #5B514A !important; font-size: 0.98rem !important; }
div[data-testid="stTabs"] div[role="tablist"] { gap: 0.25rem; border-bottom: 1px solid #E6DCCF; }
div[data-testid="stTabs"] button[data-baseweb="tab"] {
    font-weight: 600; color: #8A7F76; font-size: 0.96rem; padding: 0.75rem 1rem; border-radius: 10px 10px 0 0;
}
div[data-testid="stTabs"] button[data-baseweb="tab"]:hover { color: #B85042; background: rgba(184,80,66,0.05); }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #B85042 !important; }
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] { background-color: #B85042 !important; height: 3px !important; border-radius: 3px; }
div[data-testid="stTabs"] div[data-baseweb="tab-border"] { display: none; }
[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #EBE2D6; border-radius: 18px; padding: 1.1rem 1.3rem;
    box-shadow: 0 10px 28px rgba(43,38,34,0.07);
}
[data-testid="stMetricLabel"] p { font-weight: 600; color: #5B514A; font-size: 0.95rem; }
[data-testid="stMetricValue"] { font-family: Fraunces, Georgia, serif; color: #2B2622; font-size: 2.2rem !important; }
div[data-testid="stImage"] {
    background: #FFFFFF; border: 1px solid #EBE2D6; border-radius: 18px; padding: 16px 18px 10px 18px;
    box-shadow: 0 10px 28px rgba(43,38,34,0.07); margin-bottom: 0.9rem;
}
div[data-testid="stImage"] img { border-radius: 8px; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #EBE2D6; box-shadow: 0 6px 18px rgba(43,38,34,0.05); }
div[data-testid="stAlert"] { border-radius: 14px; border: none; }
hr { border-color: #E6DCCF !important; }
section[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(180deg, #2B2622 0%, #3A322D 100%);
    border-right: none;
}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #F7F3EE !important; }
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] { color: #E9DFD3 !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] input { background-color: #433A34 !important; border-color: #5A4E46 !important; color: #F7F3EE !important; }
section[data-testid="stSidebar"] div[data-baseweb="base-input"], section[data-testid="stSidebar"] div[data-baseweb="input"] { background-color: #433A34 !important; }
section[data-testid="stSidebar"] div[data-baseweb="base-input"] input { color: #F7F3EE !important; -webkit-text-fill-color: #F7F3EE !important; }
section[data-testid="stSidebar"] div[data-testid="stSliderThumbValue"] { color: #F7F3EE !important; }
section[data-testid="stSidebar"] [role="slider"] { background-color: #E7A77F !important; border-color: #E7A77F !important; }
section[data-testid="stSidebar"] hr { border-color: #5A4E46 !important; }
section[data-testid="stSidebar"] [data-testid="stDateInput"] [data-baseweb="input"], section[data-testid="stSidebar"] [data-testid="stDateInput"] [data-baseweb="base-input"] { background-color: #433A34 !important; }
section[data-testid="stSidebar"] [data-testid="stDateInput"] input { color: #2B2622 !important; -webkit-text-fill-color: #2B2622 !important; font-weight: 500; }
section[data-testid="stSidebar"] div[data-testid="stAlert"] { background: #4A3B33 !important; }
.hero-badge {
    display: inline-block; padding: 0.3rem 0.8rem; border-radius: 999px; background: #F4E4D6; color: #B85042;
    font-weight: 600; font-size: 0.82rem; letter-spacing: 0.4px; margin-bottom: 0.6rem;
}
[data-baseweb="tab-list"] { gap: 1.6rem !important; border-bottom: 1px solid #E6DCCF; }
[role="tab"] { color: #5C524B !important; opacity: 1 !important; padding: 0.7rem 0.4rem !important; font-weight: 600 !important; }
[role="tab"] *, [role="tab"] p { color: #5C524B !important; opacity: 1 !important; }
[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] * { color: #B85042 !important; }
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] * { color: #2B2622 !important; opacity: 1 !important; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"], section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] * { color: #F3EBE0 !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"], [data-testid="stSlider"] [data-testid="stThumbValue"] { color: #B85042 !important; opacity: 1 !important; }
</style>
"""

import inspect
_PYPLOT_WIDTH_NEW = "width" in inspect.signature(st.pyplot).parameters


def show(fig):
    if fig.get_size_inches()[0] < 8:
        fig.set_size_inches(5.6, fig.get_size_inches()[1])
    fig.tight_layout()
    if _PYPLOT_WIDTH_NEW:
        st.pyplot(fig, width="stretch")
    else:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.markdown(THEME_CSS, unsafe_allow_html=True)

if not Path("model_bundle_v2.joblib").exists():
    st.error("model_bundle_v2.joblib not found — run `step10_advanced_models.py` first.")
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load("model_bundle_v2.joblib")


@st.cache_data
def load_csv(name):
    p = Path(name)
    return pd.read_csv(p) if p.exists() else None


B = load_bundle()
MODELS = B["models"]
FEATS, NUM = B["feats"], B["num"]
THR = B["thresholds"]
DEF = B["defaults"]
ALERT_THR = B["alert_thresholds"]
QM = B["qmodels"]
TEST = B["test_df"].copy()
TEST["Date"] = pd.to_datetime(TEST["Date"])
BASE_RATE = B["base_rate_train"]
DAYS = oc.DAYS
NICE = {"LogReg": "Logistic Regression", "RandomForest": "Random Forest",
        "LogReg_base": "Logistic Regression (6 base features)"}
MAIN = [m for m in ["LogReg", "RandomForest"] if m in MODELS]
FEAT_LABEL = {"prev_otp": "Yesterday's OTP", "roll7_prev": "7-day rolling OTP", "load_factor": "Load factor",
              "industry_prev_otp": "Other airlines' OTP yesterday", "lf_change": "Load factor vs last 7 days",
              "is_holiday_window": "Holiday window", "is_peak_travel": "Peak travel period",
              "doy_sin": "Time of year (sin)", "doy_cos": "Time of year (cos)", "season": "Season",
              "day_of_week": "Day of week"}
REP_DATES = {"winter_fog": (1, 10), "summer": (4, 15), "monsoon": (7, 20), "post_monsoon": (10, 25)}


def make_rows(base: dict, n: int = 1) -> pd.DataFrame:
    return pd.DataFrame([base] * n)[FEATS]


def predict(name: str, X: pd.DataFrame) -> np.ndarray:
    cm, feats = MODELS[name]
    return cm.predict_proba(X[feats])[:, 1]


def scenario_dict(airline, d, prev_otp, roll7, lf, lf_change, industry, season_override=None) -> dict:
    row = {"airline": airline, "prev_otp": prev_otp, "roll7_prev": roll7, "load_factor": lf,
           "lf_change": lf_change, "industry_prev_otp": industry}
    row.update(oc.calendar_row(d))
    if season_override:
        row["season"] = season_override
    return row


def explain(name: str, row: dict, airline: str) -> pd.DataFrame:
    """Occlusion explanation: change in probability when one input is reset to the airline's typical value."""
    X = make_rows(row)
    p0 = predict(name, X)[0]
    ref = dict(DEF[airline])
    out = []
    for f in [f for f in FEATS if f != "airline"]:
        if f in ("doy_cos",):
            continue
        Xr = X.copy()
        if f == "doy_sin":
            Xr[["doy_sin", "doy_cos"]] = [B["reference_row"]["doy_sin"], B["reference_row"]["doy_cos"]]
            label = "Time of year"
        elif f in ("season", "day_of_week"):
            Xr[f] = B["reference_row"][f]
            label = FEAT_LABEL[f]
        else:
            Xr[f] = ref.get(f, B["reference_row"].get(f))
            label = FEAT_LABEL.get(f, f)
        out.append({"feature": label, "contribution": p0 - predict(name, Xr)[0]})
    return pd.DataFrame(out).sort_values("contribution")


@st.cache_data(show_spinner=False)
def monte_carlo(airline, start_date, history, lf, lf_change, industry, industry_shock, model_name,
                n_paths, horizon=7, seed=0, season_override=None):
    """Simulates OTP paths with the recalibrated quantile forecaster and scores P(bad) on each path.
    history: tuple of the last >=7 daily OTP values ending with Day 0."""
    rng = np.random.default_rng(seed)
    hist = np.tile(np.array(history, dtype=float), (n_paths, 1))
    med_gap = DEF[airline]["median_otp"] - DEF[airline]["industry_prev_otp"]
    otp_paths, p_paths = [], []
    for k in range(1, horizon + 1):
        d = pd.Timestamp(start_date) + pd.Timedelta(days=k)
        base = scenario_dict(airline, d, 0.0, 0.0, lf, lf_change, industry, season_override)
        X = make_rows(base, n_paths)
        X["prev_otp"] = hist[:, -1]
        X["roll7_prev"] = hist[:, -7:].mean(axis=1)
        if industry_shock:
            X["industry_prev_otp"] = np.clip(hist[:, -1] - med_gap, 0, 100)
        p_paths.append(predict(model_name, X))
        Q = oc.predict_quantiles(QM, X)
        otp = oc.sample_from_quantiles(Q, rng)
        otp_paths.append(otp)
        hist = np.column_stack([hist, otp])
    return np.column_stack(otp_paths), np.column_stack(p_paths)


def bar_probs(ax, names, probs, cutoff):
    colors = [TERRA if p >= cutoff else SAGE for p in probs]
    ax.barh([NICE[n] for n in names], np.array(probs) * 100, color=colors)
    ax.axvline(BASE_RATE * 100, color=MUTED, ls=":", label=f"Historical base rate ({BASE_RATE:.0%})")
    ax.axvline(cutoff * 100, color=INK, ls="--", label=f"Alert threshold ({cutoff:.0%})")
    for i, p in enumerate(probs):
        ax.text(p * 100 + 1, i, f"{p:.0%}", va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Calibrated probability of a bad OTP day (%)")
    ax.invert_yaxis()
    ax.legend(fontsize=7, loc="lower right")


st.markdown('<div class="hero-badge">CALIBRATED RISK · 4 CORE AIRLINES</div>', unsafe_allow_html=True)
st.title("Airline OTP Disruption & Risk Simulator")
st.caption("Calibrated probabilities: 20% means about 1 in 5 such days was historically a bad day. "
           "Bad day = OTP at or below the airline's own training-period 20th percentile.")

st.sidebar.header("Scenario Inputs")
airline = st.sidebar.selectbox("Airline", oc.CORE_AIRLINES)
D = DEF[airline]
scen_date = st.sidebar.date_input("Scenario date", value=date(2026, 1, 12),
                                  help="Season, weekday, holiday and peak-travel flags are derived from the date.")
cal = oc.calendar_row(scen_date)
override = st.sidebar.checkbox("Override season manually", value=False)
season = st.sidebar.selectbox("Season", oc.SEASONS, index=oc.SEASONS.index(cal["season"])) if override else cal["season"]
flags = [season.replace("_", " "), cal["day_of_week"]]
if cal["is_holiday_window"]:
    flags.append("holiday window")
if cal["is_peak_travel"]:
    flags.append("peak travel")
st.sidebar.caption("Derived: " + " · ".join(flags))

med_otp, bad_cut = round(D["median_otp"], 1), round(D["bad_threshold"], 1)
prev_otp = st.sidebar.slider("Yesterday's OTP (%)", 30.0, 100.0, float(round(D["prev_otp"], 1)), 0.5)
roll7_prev = st.sidebar.slider("7-Day Rolling OTP (%)", 30.0, 100.0, float(round(D["roll7_prev"], 1)), 0.5)
load_factor = st.sidebar.slider("Passenger Load Factor (%)", 50.0, 100.0, float(round(D["load_factor"], 1)), 0.5)
lf_change = st.sidebar.slider("Load factor vs last 7 days (pp)", -15.0, 15.0, 0.0, 0.5)
industry = st.sidebar.slider("Other airlines' OTP yesterday (%)", 30.0, 100.0,
                             float(round(D["industry_prev_otp"], 1)), 0.5,
                             help="Mean OTP of the other three core airlines on the previous day "
                                  "(captures industry-wide fog / ATC events).")
cutoff = st.sidebar.slider("Alert Probability Threshold", 0.05, 0.90,
                           float(round(ALERT_THR.get("LogReg", 0.3) * 20) / 20), 0.05,
                           help="Default = threshold that maximised F1 on the out-of-fold calibration year.")

gap = prev_otp - roll7_prev
if not (D["gap_lo"] <= gap <= D["gap_hi"]):
    st.sidebar.warning(f"Yesterday ({prev_otp:.0f}%) vs 7-day average ({roll7_prev:.0f}%) differ by {gap:+.0f} pp — "
                       f"{airline} never showed a gap outside [{D['gap_lo']:.0f}, {D['gap_hi']:+.0f}] pp in training. "
                       "Treat the prediction as an extrapolation.")
st.sidebar.markdown("---")
st.sidebar.write(f"**{airline} median OTP (train):** {med_otp}%")
st.sidebar.write(f"**{airline} bad-day threshold (20th pct, train):** {bad_cut}%")

row = scenario_dict(airline, scen_date, prev_otp, roll7_prev, load_factor, lf_change, industry,
                    season if override else None)
X1 = make_rows(row)

tabs = st.tabs(["1. What-If & Explain", "2. 7-Day Cascade (Monte Carlo)", "3. Historical Replay",
                "4. Test Set, Calibration & Costs", "5. Airlines & Seasons", "6. Robustness"])

with tabs[0]:
    probs = {m: float(predict(m, X1)[0]) for m in MAIN}
    cols = st.columns(len(MAIN))
    for c, m in zip(cols, MAIN):
        alert = probs[m] >= cutoff
        c.metric(NICE[m], f"{probs[m]:.1%}", "BAD DAY ALERT" if alert else "Normal day",
                 delta_color="inverse" if alert else "normal")

    left, right = st.columns([1.15, 1])
    with left:
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        bar_probs(ax, MAIN, [probs[m] for m in MAIN], cutoff)
        ax.set_title("All models, same scenario", fontsize=10)
        fig.tight_layout()
        show(fig)
        plt.close(fig)

        exp_model = st.selectbox("Explain the prediction of", MAIN, format_func=NICE.get, key="exp_model")
        ex = explain(exp_model, row, airline)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.barh(ex.feature, ex.contribution * 100, color=np.where(ex.contribution > 0, TERRA, OLIVE))
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_xlabel("Percentage points added to bad-day risk vs the airline's typical value")
        ax.set_title(f"Why {NICE[exp_model]} says {probs[exp_model]:.0%}", fontsize=10)
        fig.tight_layout()
        show(fig)
        plt.close(fig)
        st.caption("Each bar: how much the probability falls (green) or rises (red) when that single input is reset "
                   "to the airline's typical training value, holding everything else fixed.")

    with right:
        grid = np.arange(30, 100.5, 0.5)
        Xg = make_rows(row, len(grid))
        Xg["prev_otp"] = grid
        pg = predict(exp_model, Xg)
        st.subheader("Counterfactual")
        if probs[exp_model] >= cutoff:
            ok = grid[pg < cutoff]
            if len(ok):
                st.write(f"The **{NICE[exp_model]}** alert switches off if yesterday's OTP had been "
                         f"**≥ {ok.min():.1f}%** (now {prev_otp:.1f}%), all else equal.")
            else:
                st.write("No value of yesterday's OTP alone switches the alert off: the other inputs drive the risk.")
        else:
            bad = grid[pg >= cutoff]
            if len(bad):
                st.write(f"An alert would be raised if yesterday's OTP fell to **≤ {bad.max():.1f}%** "
                         f"(now {prev_otp:.1f}%), all else equal.")
            else:
                st.write("Even a very poor yesterday would not trigger an alert under these conditions.")
        fig, ax = plt.subplots(figsize=(5.5, 2.6))
        ax.plot(grid, pg * 100, color=TERRA, lw=2.4)
        ax.axhline(cutoff * 100, color=INK, ls="--", lw=1)
        ax.axvline(prev_otp, color="gold", lw=2)
        ax.axvline(bad_cut, color=TERRA, ls=":", lw=1.2, label="bad-day cutoff")
        ax.set_xlabel("Yesterday's OTP (%)")
        ax.set_ylabel("P(bad) %")
        ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)
        plt.close(fig)


with tabs[1]:
    st.subheader("Multi-day disruption cascade — Monte Carlo with uncertainty")
    st.caption("Each simulated path draws the next day's OTP from the quantile forecaster (recalibrated so its "
               "intervals hold their nominal coverage), feeds it back as yesterday's OTP / 7-day average, "
               "and scores the bad-day probability with the chosen classifier.")
    c0, c1, c2, c3, c4 = st.columns([0.8, 1, 1, 1.2, 1])
    shock_len = c0.select_slider("Shock length (days)", [1, 2, 3], value=1,
                                 help="1 = isolated hiccup; 3 = a sustained spell (Step 5 streak types).")
    shock = c1.slider("Day 0 shock OTP (%)", 30.0, 95.0, float(max(35.0, round(bad_cut - 8, 1))), 0.5)
    n_paths = c2.select_slider("Simulated paths", [200, 500, 1000, 2000], value=500)
    mc_model = c3.selectbox("Classifier for P(bad)", MAIN, format_func=NICE.get, key="mc_model")
    ind_shock = c4.checkbox("Industry-wide event", value=True,
                            help="Other airlines were hit too (e.g. Delhi fog), so their OTP yesterday falls with yours.")
    history = tuple([roll7_prev] * (7 - shock_len) + [shock] * shock_len)
    otp_p, p_p = monte_carlo(airline, str(scen_date), history, load_factor, lf_change, industry, ind_shock,
                             mc_model, n_paths, season_override=season if override else None)
    k = np.arange(1, 8)
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        pc = np.percentile(otp_p, [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(k, pc[0], pc[4], alpha=0.25, color=SAGE, label="90% of paths")
        ax.fill_between(k, pc[1], pc[3], alpha=0.45, color=SAGE, label="50% of paths")
        ax.plot(k, pc[2], color=INK, marker="o", label="Median path")
        ax.plot([0, 1], [shock, pc[2][0]], color=INK, ls=":")
        ax.scatter([0], [shock], color=TERRA, zorder=5, label="Day 0 shock")
        ax.axhline(bad_cut, color=TERRA, ls="--", lw=1, label=f"Bad-day cutoff {bad_cut}%")
        ax.axhline(med_otp, color=MUTED, ls=":", lw=1, label=f"Median OTP {med_otp}%")
        ax.set_xlabel("Days after shock")
        ax.set_ylabel("Simulated OTP (%)")
        ax.set_title(f"{airline}: OTP recovery fan chart", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        pm = p_p.mean(axis=0)
        ax.fill_between(k, np.percentile(p_p, 10, axis=0) * 100, np.percentile(p_p, 90, axis=0) * 100,
                        alpha=0.25, color=TERRA, label="10-90% band across paths")
        ax.plot(k, pm * 100, marker="o", color=TERRA, label=f"{NICE[mc_model]} (mean over paths)")
        ax.plot(k, (otp_p <= THR[airline]).mean(axis=0) * 100, marker="s", color=INK,
                label="Share of simulated paths below cutoff")
        ax.axhline(20, color=MUTED, ls=":", label="20% baseline")
        ax.set_ylim(0, 100)
        ax.set_xlabel("Days after shock")
        ax.set_ylabel("Bad-day probability (%)")
        ax.set_title("Risk trajectory", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)
        plt.close(fig)
    rec = (otp_p > THR[airline]).argmax(axis=1) + 1
    rec[(otp_p <= THR[airline]).all(axis=1)] = 8
    st.write(f"**Recovery:** in {np.mean(rec == 1):.0%} of paths the very next day is already above the cutoff; "
             f"median time back above the cutoff = **{np.median(rec):.0f} day(s)**; "
             f"{np.mean(rec == 8):.0%} of paths stay at or below it for all 7 days.")


with tabs[2]:
    st.subheader("Historical replay — pick a real held-out day")
    sub = TEST[TEST.airline == airline].sort_values("Date").reset_index(drop=True)
    only_bad = st.checkbox("Only show actual bad days", value=False)
    pool = sub[sub.y == 1] if only_bad else sub
    pick = st.selectbox("Test date", pool.Date.dt.date.tolist(), index=min(len(pool) - 1, len(pool) // 2))
    r = sub[sub.Date.dt.date == pick].iloc[0]
    Xr = r[FEATS].to_frame().T.astype({f: float for f in NUM})
    c = st.columns(len(MAIN) + 1)
    c[0].metric("Actual OTP", f"{r.otp:.1f}%", "BAD DAY" if r.y == 1 else "good day",
                delta_color="inverse" if r.y == 1 else "normal")
    for ci, m in zip(c[1:], MAIN):
        p = float(predict(m, Xr)[0])
        hit = (p >= cutoff) == bool(r.y)
        ci.metric(NICE[m], f"{p:.0%}", "correct" if hit else "wrong", delta_color="normal" if hit else "inverse")
    st.caption(f"Inputs that day — yesterday {r.prev_otp:.1f}%, 7-day avg {r.roll7_prev:.1f}%, LF {r.load_factor:.1f}%, "
               f"other airlines yesterday {r.industry_prev_otp:.1f}%, {r.season}, {r.day_of_week}.")

    pos = sub.index[sub.Date.dt.date == pick][0]
    past = sub.iloc[max(0, pos - 6):pos + 1]
    fut = sub.iloc[pos + 1:pos + 8]
    contiguous = (len(past) == 7 and past.Date.diff().dropna().eq(pd.Timedelta(days=1)).all())
    if contiguous and len(fut):
        otp_r, _ = monte_carlo(airline, str(pick), tuple(past.otp.tolist()), float(r.load_factor), 0.0,
                               float(r.industry_prev_otp), True, MAIN[0], 500)
        kk = np.arange(1, 8)
        pc = np.percentile(otp_r, [5, 50, 95], axis=0)
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.plot((past.Date - pd.Timestamp(pick)).dt.days, past.otp, "o-", color=INK, label="Actual (history)")
        ax.fill_between(kk, pc[0], pc[2], alpha=0.35, color=SAGE, label="Simulated 90% band")
        ax.plot(kk, pc[1], color=OLIVE, label="Simulated median")
        ax.plot((fut.Date - pd.Timestamp(pick)).dt.days, fut.otp, "o-", color=TERRA, label="What actually happened")
        ax.axhline(THR[airline], color=TERRA, ls="--", lw=1)
        ax.set_xlabel("Days relative to the chosen date")
        ax.set_ylabel("OTP (%)")
        ax.set_title("Next 7 days: simulated forecast vs reality", fontsize=10)
        ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)
        plt.close(fig)
        hits = [(pc[0][i] <= v <= pc[2][i]) for i, v in enumerate(fut.otp.values[:7])
                if (fut.Date.iloc[i] - pd.Timestamp(pick)).days == i + 1]
        if hits:
            st.caption(f"{np.mean(hits):.0%} of the following actual days fell inside the simulated 90% band.")
    else:
        st.info("The 7 days before this date are not all reported, so the forward simulation is skipped.")

with tabs[3]:
    model_choice = st.selectbox("Model for test-set evaluation", list(MODELS), format_func=NICE.get,
                                index=list(MODELS).index("LogReg") if "LogReg" in MODELS else 0)
    probs_t = TEST[f"p_{model_choice}"].values
    y_t = TEST.y.values

    st.markdown("**Choose the threshold by cost** — what does a false alarm cost relative to a missed bad day?")
    cc1, cc2, cc3 = st.columns(3)
    c_fp = cc1.number_input("Cost of a false alarm", 0.0, 100.0, 1.0, 0.5)
    c_fn = cc2.number_input("Cost of a missed bad day", 0.0, 100.0, 4.0, 0.5)
    grid = np.linspace(0.02, 0.95, 94)
    costs = [c_fp * np.sum((probs_t >= t) & (y_t == 0)) + c_fn * np.sum((probs_t < t) & (y_t == 1)) for t in grid]
    t_best = float(grid[int(np.argmin(costs))])
    use_cost = cc3.checkbox(f"Use cost-optimal threshold ({t_best:.2f})", value=False)
    thr_eval = t_best if use_cost else cutoff
    st.caption("In a real deployment the cost-optimal threshold would be chosen on training data; it is computed "
               "on the test set here purely as an illustration of the trade-off.")
    pred_t = (probs_t >= thr_eval).astype(int)

    m = st.columns(6)
    m[0].metric("Precision", f"{precision_score(y_t, pred_t, zero_division=0):.3f}")
    m[1].metric("Recall", f"{recall_score(y_t, pred_t, zero_division=0):.3f}")
    m[2].metric("F1", f"{f1_score(y_t, pred_t, zero_division=0):.3f}")
    m[3].metric("ROC-AUC", f"{roc_auc_score(y_t, probs_t):.3f}")
    m[4].metric("PR-AUC", f"{average_precision_score(y_t, probs_t):.3f}", f"base rate {y_t.mean():.2f}",
                delta_color="off")
    m[5].metric("Brier", f"{brier_score_loss(y_t, probs_t):.3f}",
                f"climatology {brier_score_loss(y_t, np.full(len(y_t), BASE_RATE)):.3f}", delta_color="off")

    a, c_ = st.columns([1, 1.1])
    with a:
        cmx = confusion_matrix(y_t, pred_t)
        fig, ax = plt.subplots(figsize=(4, 3.6))
        ax.imshow(cmx, cmap="Oranges")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Good", "Pred Bad"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Actual Good", "Actual Bad"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cmx[i, j], ha="center", va="center", fontsize=13, fontweight="bold", color="white" if cmx[i, j] > cmx.max() * 0.5 else INK)
        ax.set_title(f"Confusion matrix (threshold {thr_eval:.2f})", fontsize=9)
        fig.tight_layout()
        show(fig)
        plt.close(fig)
    with c_:
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        ax.plot(grid, np.array(costs) / len(y_t), color=INK, lw=2)
        ax.axvline(t_best, color=OLIVE, ls="--", label=f"cost-optimal {t_best:.2f}")
        ax.axvline(cutoff, color=MUTED, ls=":", label=f"sidebar {cutoff:.2f}")
        ax.set_xlabel("Alert threshold")
        ax.set_ylabel("Expected cost per airline-day")
        ax.set_title(f"Cost curve (FP={c_fp:g}, FN={c_fn:g})", fontsize=9)
        ax.legend(fontsize=7)
        fig.tight_layout()
        show(fig)
        plt.close(fig)

    s2 = TEST[TEST.airline == airline].sort_values("Date")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
    ax1.plot(s2.Date, s2.otp, color=INK, lw=1.6, label="Actual OTP")
    ax1.fill_between(s2.Date, s2.q10, s2.q90, color=SAGE, alpha=0.35, label="Forecast 80% band (day-ahead)")
    ax1.axhline(THR[airline], color=TERRA, ls="--", lw=1, label=f"Bad cutoff ({THR[airline]:.1f}%)")
    ax1.set_ylabel("OTP (%)")
    ax1.set_title(f"{airline} held-out test timeline", fontsize=10)
    ax1.legend(fontsize=7)
    ax2.plot(s2.Date, s2[f"p_{model_choice}"], color=CORAL, label="Predicted bad-day probability")
    ax2.axhline(thr_eval, color=INK, ls="--", lw=1, label=f"Alert threshold ({thr_eval:.2f})")
    bd = s2[s2.y == 1]
    ax2.scatter(bd.Date, bd[f"p_{model_choice}"], color=TERRA, s=14, zorder=4, label="Actual bad day")
    ax2.set_ylabel("Probability")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    show(fig)
    plt.close(fig)

with tabs[4]:
    st.subheader("Same scenario, every airline")
    rel_mode = st.checkbox("Express OTP inputs relative to each airline's own median", value=True,
                           help="Yesterday's OTP of 75% is a terrible day for Indigo but a good one for Spicejet. "
                                "This shifts the OTP inputs by the same amount from each airline's median.")
    cmp_model = st.selectbox("Model", MAIN, format_func=NICE.get, key="cmp_model")
    grid_rows = []
    for a in oc.CORE_AIRLINES:
        shift = DEF[a]["median_otp"] - D["median_otp"] if rel_mode else 0.0
        for s, (mo, dd) in REP_DATES.items():
            rr = scenario_dict(a, date(pd.Timestamp(scen_date).year, mo, dd), prev_otp + shift, roll7_prev + shift,
                               load_factor, lf_change, industry)
            grid_rows.append({"airline": a, "season": s, "p": float(predict(cmp_model, make_rows(rr))[0])})
    gdf = pd.DataFrame(grid_rows).pivot(index="airline", columns="season", values="p")[oc.SEASONS]
    left, _ = st.columns([1, 1.2])
    with left:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        im = ax.imshow(gdf.values * 100, cmap="OrRd", vmin=0, vmax=100)
        ax.set_xticks(range(4))
        ax.set_xticklabels([s.replace("_", "\n") for s in gdf.columns], fontsize=8)
        ax.set_yticks(range(len(gdf)))
        ax.set_yticklabels(gdf.index)
        for i in range(gdf.shape[0]):
            for j in range(gdf.shape[1]):
                ax.text(j, i, f"{gdf.values[i, j]:.0%}", ha="center", va="center", fontsize=10, fontweight="bold", color="white" if gdf.values[i, j] > 0.55 else INK)
        plt.colorbar(im, ax=ax, label="P(bad) %")
        ax.set_title("Predicted risk: airline × season (other inputs from sidebar)", fontsize=9)
        st.caption("Risk GIVEN the sidebar inputs. With a normal yesterday, season adds little; most of the raw "
                   "winter-fog excess (right) arrives through poor previous days, i.e. the carryover channel.")
        fig.tight_layout()
        show(fig)
        plt.close(fig)


with tabs[5]:
    st.subheader("Is it real? Permutation (shuffled-data) tests")
    ns, nm = load_csv("step9_null_season.csv"), load_csv("step9_null_model.csv")
    if ns is not None:
        st.write("**Seasonal clustering vs circular-shift null** (keeps day-to-day persistence, breaks calendar alignment)")
        st.dataframe(ns.round(4), hide_index=True)
        st.write("**Classifier vs block-shuffled-label null**")
        st.dataframe(nm.round(4), hide_index=True)
        if Path("step9_null_tests.png").exists():
            st.image("step9_null_tests.png")
    else:
        st.info("Run step9_null_tests.py to add the permutation tests here.")
