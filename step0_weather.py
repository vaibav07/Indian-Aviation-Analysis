"""
step0_weather.py — OPTIONAL: downloads historical weather for India's main hubs from the free Open-Meteo
archive API (no key needed) and writes weather_daily.csv. Run it once (needs internet), then rerun
step10 / step8b / app: otp_common picks the file up automatically and adds four PREVIOUS-DAY features:

  wx_prev_rain_max        max daily rainfall (mm) across the hubs           -> monsoon disruption
  wx_prev_fog_hours_del   Delhi night/morning hours (00-09 IST) with RH >= 95% and T - dew point <= 1 C
  wx_prev_fog_hours_max   the same fog proxy, max across hubs
  wx_prev_wind_max        max daily wind speed (km/h) across hubs

Weather of day t is shifted to t+1 inside otp_common.merge_weather(), so a model only ever sees
weather that had already happened before the day it predicts (anti-leakage rule preserved).
This directly addresses the proposal's main limitation ("no cause-level data such as weather").
"""
import sys
import time

import pandas as pd

try:
    import requests
except ImportError:
    sys.exit("pip install requests")

HUBS = {"DEL": (28.5562, 77.1000), "BOM": (19.0896, 72.8656), "BLR": (13.1986, 77.7066),
        "CCU": (22.6547, 88.4467), "HYD": (17.2403, 78.4294), "MAA": (12.9941, 80.1709)}
START, END = "2022-12-01", pd.Timestamp.today().strftime("%Y-%m-%d")
URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch(lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "daily": "precipitation_sum,wind_speed_10m_max",
              "hourly": "temperature_2m,dew_point_2m,relative_humidity_2m",
              "timezone": "Asia/Kolkata"}
    for attempt in range(4):
        r = requests.get(URL, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()


frames = []
for code, (lat, lon) in HUBS.items():
    print(f"Downloading {code} ...")
    js = fetch(lat, lon, START, END)
    d = pd.DataFrame(js["daily"]).rename(columns={"time": "Date"})
    h = pd.DataFrame(js["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h[h["time"].dt.hour < 9]
    h["fog"] = (h["relative_humidity_2m"] >= 95) & ((h["temperature_2m"] - h["dew_point_2m"]) <= 1.0)
    fog = h.groupby(h["time"].dt.strftime("%Y-%m-%d"))["fog"].sum().rename("fog_hours").reset_index() \
        .rename(columns={"time": "Date"})
    d = d.merge(fog, on="Date", how="left")
    d["hub"] = code
    frames.append(d)

w = pd.concat(frames)
w["Date"] = pd.to_datetime(w["Date"])
out = w.groupby("Date").agg(rain_max=("precipitation_sum", "max"), wind_max=("wind_speed_10m_max", "max"),
                            fog_hours_max=("fog_hours", "max")).reset_index()
out = out.merge(w[w.hub == "DEL"][["Date", "fog_hours"]].rename(columns={"fog_hours": "fog_hours_del"}),
                on="Date", how="left")
out = out.dropna(how="all", subset=["rain_max", "wind_max", "fog_hours_max"])
out.to_csv("weather_daily.csv", index=False)
print(f"Saved weather_daily.csv: {len(out)} days, {out.Date.min().date()} .. {out.Date.max().date()}")
print(out.describe().round(2).to_string())
