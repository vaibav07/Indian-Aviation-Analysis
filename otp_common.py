"""
otp_common.py — shared helpers for the v2 extension scripts (step8b, step9, step10) and app.py.

Follows the project's ground rules exactly:
  * START_DATE = 2023-01-01, MIN_DAYS = 300, TEST_START = 2025-09-01, BAD_DAY_QUANTILE = 0.20
  * prev_otp built BEFORE date filtering and set to NaN when the previous record is not exactly 1 day earlier
  * roll7_prev = s.shift(1).rolling(7, min_periods=4).mean()
  * bad-day thresholds computed on the TRAINING window only (per airline)
  * encoders / scalers / PCA / calibration fitted on training data only

New, leakage-safe features (all use information available before day t starts):
  * industry_prev_otp : mean OTP of the OTHER core airlines on day t-1 (gap-safe)
  * lf_change         : load_factor(t) - mean(load_factor over the previous 7 records)
  * is_holiday_window : within +/-2 days of an Indian national/festival holiday
  * is_peak_travel    : Diwali +/-7 days, 20 Dec - 5 Jan, 15 May - 15 Jun
  * doy_sin, doy_cos  : cyclical day-of-year (captures timing WITHIN a season, e.g. peak fog in early Jan)
"""
from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

START_DATE = "2023-01-01"
MIN_DAYS = 300
TEST_START = "2025-09-01"
BAD_DAY_QUANTILE = 0.20
VAL_DAYS = 180
CAL_DAYS = 365
CAL_FOLDS = 4
CORE_AIRLINES = ["Indigo", "Spicejet", "Air India", "Akasa Air"]
RANDOM_STATE = 42
STALE_SHARE = 0.5
STALE_AIRLINES: list = []

SEASON_MAP = {6: "monsoon", 7: "monsoon", 8: "monsoon", 9: "monsoon",
              10: "post_monsoon", 11: "post_monsoon",
              12: "winter_fog", 1: "winter_fog", 2: "winter_fog",
              3: "summer", 4: "summer", 5: "summer"}
SEASONS = ["winter_fog", "summer", "monsoon", "post_monsoon"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

CAT = ["airline", "season", "day_of_week"]
NUM_BASE = ["prev_otp", "roll7_prev", "load_factor"]
NUM_EXT = NUM_BASE + ["industry_prev_otp", "lf_change", "is_holiday_window",
                      "is_peak_travel", "doy_sin", "doy_cos"]

MONO_DECREASING = {"prev_otp", "roll7_prev", "industry_prev_otp"}

HERE = Path(__file__).resolve().parent


def find_daily_csv() -> Path:
    candidates = [HERE / "aggregated" / "daily.csv", HERE / "daily.csv",
                  HERE / "india-aviation-traffic" / "aggregated" / "daily.csv",
                  HERE.parent / "aggregated" / "daily.csv",
                  HERE.parent / "india-aviation-traffic" / "aggregated" / "daily.csv"]
    env = os.environ.get("OTP_DAILY_CSV")
    if env:
        candidates.insert(0, Path(env))
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Could not find aggregated/daily.csv. Put it next to these scripts (aggregated/daily.csv) "
        "or set the environment variable OTP_DAILY_CSV to its path.")


def _pct(x: pd.Series) -> pd.Series:
    return pd.to_numeric(x.astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")


def _std_airline(name: str) -> str:
    name = name.strip()
    return "Air Asia" if name in ("Air Asia India", "AirAsia India", "AirAsia") else name


def load_long(core_only: bool = False) -> pd.DataFrame:
    """Rebuilds the long (Date, airline) table with the documented step1_2 logic, plus v2 features."""
    raw = pd.read_csv(find_daily_csv())
    raw["Date"] = pd.to_datetime(raw["Date"])
    otp_cols = [c for c in raw.columns if c.startswith("On Time Performance (")]
    lf_cols = [c for c in raw.columns if c.startswith("Passenger Load Factor (")]

    def melt(cols, value):
        m = raw[["Date"] + cols].melt(id_vars="Date", var_name="airline", value_name=value)
        m["airline"] = m["airline"].str.extract(r"\((.*)\)")[0].map(_std_airline)
        m[value] = _pct(m[value])
        return m

    df = melt(otp_cols, "otp").merge(melt(lf_cols, "load_factor"), on=["Date", "airline"], how="left")
    df = df.dropna(subset=["otp"]).sort_values(["airline", "Date"]).reset_index(drop=True)

    g = df.groupby("airline")
    df["prev_date"] = g["Date"].shift(1)
    df["prev_otp"] = g["otp"].shift(1)
    df.loc[(df["Date"] - df["prev_date"]) != pd.Timedelta(days=1), "prev_otp"] = np.nan
    df["roll7_prev"] = g["otp"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
    df["lf_roll7_prev"] = g["load_factor"].transform(lambda s: s.shift(1).rolling(7, min_periods=4).mean())
    df["lf_change"] = df["load_factor"] - df["lf_roll7_prev"]

    core = df[df["airline"].isin(CORE_AIRLINES)][["Date", "airline", "otp"]]
    tot = core.groupby("Date")["otp"].agg(["sum", "count"]).reset_index()
    tot["Date"] = tot["Date"] + pd.Timedelta(days=1)
    df = df.merge(tot.rename(columns={"sum": "_s", "count": "_n"}), on="Date", how="left")
    own_prev = df["prev_otp"].where(df["airline"].isin(CORE_AIRLINES), 0.0).fillna(0.0)
    own_cnt = (df["airline"].isin(CORE_AIRLINES) & df["prev_otp"].notna()).astype(int)
    denom = df["_n"] - own_cnt
    df["industry_prev_otp"] = np.where(denom > 0, (df["_s"] - own_prev) / denom.replace(0, np.nan), np.nan)
    df = df.drop(columns=["_s", "_n"])

    df = add_calendar_features(df)

    df = df[df["Date"] >= START_DATE]
    counts = df.groupby("airline")["otp"].count()
    df = df[df["airline"].isin(counts[counts >= MIN_DAYS].index)]
    stale = df.groupby("airline")["otp"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    STALE_AIRLINES[:] = sorted(stale[stale > STALE_SHARE].index)
    df = df[~df["airline"].isin(STALE_AIRLINES)]
    if core_only:
        df = df[df["airline"].isin(CORE_AIRLINES)]
    q = df.groupby("airline")["otp"].transform(lambda s: s.quantile(BAD_DAY_QUANTILE))
    df["bad_day_full"] = (df["otp"] <= q).astype(int)
    df["baseline_otp"] = df.groupby("airline")["otp"].transform("median")
    return df.sort_values(["airline", "Date"]).reset_index(drop=True)


_HOLIDAY_CACHE: dict = {}


def _holiday_dates(years) -> tuple[set, set]:
    key = tuple(sorted(set(years)))
    if key in _HOLIDAY_CACHE:
        return _HOLIDAY_CACHE[key]
    hol, diwali = set(), set()
    try:
        import holidays as _h
        for y in key:
            for d, name in _h.India(years=y).items():
                hol.add(d)
                if "Diwali" in name or "Deepavali" in name:
                    diwali.add(d)
    except Exception:
        for y in key:
            for m, d in [(1, 26), (8, 15), (10, 2), (12, 25)]:
                hol.add(date(y, m, d))
    _HOLIDAY_CACHE[key] = (hol, diwali)
    return hol, diwali


def calendar_row(d) -> dict:
    """All calendar features for a single date (used by the app's date picker)."""
    d = pd.Timestamp(d)
    hol, diwali = _holiday_dates([d.year - 1, d.year, d.year + 1])
    dd = d.date()
    win = any((dd + timedelta(days=k)) in hol for k in range(-2, 3))
    peak = (any((dd + timedelta(days=k)) in diwali for k in range(-7, 8))
            or (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 5)
            or (d.month == 5 and d.day >= 15) or (d.month == 6 and d.day <= 15))
    doy = d.dayofyear
    return {"season": SEASON_MAP[d.month], "day_of_week": DAYS[d.dayofweek],
            "is_holiday_window": int(win), "is_peak_travel": int(peak),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25))}


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    uniq = pd.Series(df["Date"].unique())
    cal = pd.DataFrame([calendar_row(d) for d in uniq])
    cal["Date"] = uniq.values
    return df.drop(columns=[c for c in cal.columns if c != "Date" and c in df.columns]).merge(cal, on="Date", how="left")


def num_features(extended: bool = True) -> list[str]:
    return list(NUM_EXT) if extended else list(NUM_BASE)


def train_thresholds(train: pd.DataFrame) -> dict:
    return train.groupby("airline")["otp"].quantile(BAD_DAY_QUANTILE).to_dict()


def label(df: pd.DataFrame, thr: dict) -> pd.Series:
    return (df["otp"] <= df["airline"].map(thr)).astype(int)


def chrono_split(df: pd.DataFrame, test_start: str = TEST_START, test_end=None):
    tr = df[df["Date"] < test_start].copy()
    te = df[df["Date"] >= test_start].copy()
    if test_end is not None:
        te = te[te["Date"] < test_end]
    return tr, te


def val_split(train: pd.DataFrame, val_days: int = VAL_DAYS):
    cut = train["Date"].max() - pd.Timedelta(days=val_days)
    return train[train["Date"] <= cut].copy(), train[train["Date"] > cut].copy()


def time_series_oof(make_est, train: pd.DataFrame, feats, target="y", predict="proba",
                    cal_days: int = CAL_DAYS, n_folds: int = CAL_FOLDS):
    """Out-of-fold predictions for the last `cal_days` of the training window.
    Each fold is predicted by a model fitted ONLY on dates before that fold (expanding window),
    so the predictions are genuinely out-of-sample but never use the test period.
    Returns (row_index, predictions)."""
    end = train["Date"].max()
    start = end - pd.Timedelta(days=cal_days)
    edges = pd.date_range(start, end, periods=n_folds + 1)
    idx, preds = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        tr_ = train[train["Date"] <= lo]
        fo = train[(train["Date"] > lo) & (train["Date"] <= hi)]
        if len(fo) == 0:
            continue
        est = make_est().fit(tr_[feats], tr_[target])
        preds.append(est.predict_proba(fo[feats])[:, 1] if predict == "proba" else est.predict(fo[feats]))
        idx.append(fo.index.values)
    return np.concatenate(idx), np.concatenate(preds)


def persistence_pred(df: pd.DataFrame, thr: dict) -> np.ndarray:
    """'bad today = bad yesterday' using the same train-only threshold. Missing yesterday -> predict good."""
    return ((df["prev_otp"] <= df["airline"].map(thr)) & df["prev_otp"].notna()).astype(int).values


def make_pre(num: list[str]) -> ColumnTransformer:
    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
    return ColumnTransformer([
        ("cat", ohe, CAT),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ], sparse_threshold=0)


def make_lr(num):
    return Pipeline([("pre", make_pre(num)),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])


def make_rf(num):
    from sklearn.ensemble import RandomForestClassifier
    return Pipeline([("pre", make_pre(num)),
                     ("clf", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                                    random_state=RANDOM_STATE, n_jobs=-1))])


def make_hgb(num, quantile):
    """Monotone HistGradientBoosting quantile regressor for next-day OTP (higher OTP yesterday -> higher OTP today)."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
        ("num", "passthrough", num)])
    cst = [0] * len(CAT) + [1 if f in MONO_DECREASING else 0 for f in num]
    cat_mask = [True] * len(CAT) + [False] * len(num)
    model = HistGradientBoostingRegressor(loss="quantile", quantile=quantile, early_stopping=False,
                                          categorical_features=cat_mask, monotonic_cst=cst, max_iter=300,
                                          learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30,
                                          l2_regularization=1.0, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("model", model)])


class CalibratedModel:
    """Wraps a fitted classifier with a Platt (sigmoid) or isotonic map fitted on a held-out validation window.
    Needed because class_weight='balanced' pushes raw probabilities far above the 20% base rate."""

    def __init__(self, base, method="sigmoid"):
        self.base, self.method = base, method

    def fit_calibration(self, X_val, y_val):
        return self.fit_calibration_from_probs(self.base.predict_proba(X_val)[:, 1], y_val)

    def fit_calibration_from_probs(self, p, y_val):
        """Fit the calibration map on out-of-sample probabilities (e.g. time-series out-of-fold predictions)."""
        p = np.asarray(p)
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression
            self.cal_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y_val)
        else:
            lo = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            self.cal_ = LogisticRegression(C=1e6, max_iter=1000).fit(lo.reshape(-1, 1), y_val)
        return self

    def raw_proba(self, X):
        return self.base.predict_proba(X)[:, 1]

    def predict_proba(self, X):
        p = self.raw_proba(X)
        if self.method == "isotonic":
            q = self.cal_.predict(p)
        else:
            lo = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            q = self.cal_.predict_proba(lo.reshape(-1, 1))[:, 1]
        return np.column_stack([1 - q, q])


def model_factories(num):
    return {
        "LogReg": lambda: make_lr(num),
        "RandomForest": lambda: make_rf(num),
    }


def best_f1_threshold(y, p) -> float:
    from sklearn.metrics import f1_score
    grid = np.linspace(0.05, 0.9, 86)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


QUANTILES = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


class _Shifted:
    def __init__(self, m, s):
        self.m, self.s = m, s

    def predict(self, X):
        return self.m.predict(X) + self.s


class ShiftedQuantiles(dict):
    """dict-like {quantile: model}; each prediction is shifted by a recalibration offset learned out-of-fold."""

    def __init__(self, models: dict, shifts: dict):
        super().__init__({q: _Shifted(models[q], shifts.get(q, 0.0)) for q in models})
        self.shifts = shifts


def predict_quantiles(qmodels: dict, X: pd.DataFrame) -> np.ndarray:
    """Returns (n, len(QUANTILES)) array, sorted along axis 1 to remove quantile crossing, clipped to 0-100."""
    Q = np.column_stack([qmodels[q].predict(X) for q in QUANTILES])
    return np.clip(np.sort(Q, axis=1), 0, 100)


def sample_from_quantiles(Q: np.ndarray, rng) -> np.ndarray:
    """Inverse-CDF sampling by linear interpolation between predicted quantiles (tails extended linearly)."""
    qs = np.array(QUANTILES)
    u = rng.uniform(0.01, 0.99, size=Q.shape[0])
    out = np.empty(Q.shape[0])
    for i in range(Q.shape[0]):
        out[i] = np.interp(u[i], qs, Q[i], left=None, right=None)
        if u[i] < qs[0]:
            out[i] = Q[i, 0] - (Q[i, 1] - Q[i, 0]) * (qs[0] - u[i]) / (qs[1] - qs[0])
        elif u[i] > qs[-1]:
            out[i] = Q[i, -1] + (Q[i, -1] - Q[i, -2]) * (u[i] - qs[-1]) / (qs[-1] - qs[-2])
    return np.clip(out, 0, 100)
