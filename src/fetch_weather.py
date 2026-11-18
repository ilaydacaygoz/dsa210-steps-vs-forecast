"""Download Istanbul weather from Open-Meteo (free, no API key).
  * actual   : ERA5 reanalysis archive (what really happened)
  * forecast : Previous-Runs API, *_previous_day1 = the forecast issued ~24 h earlier
                (i.e. what the weather app said the evening/morning before)
Hourly data are aggregated to daytime (08-22 local) daily features."""
import json, time, sys, urllib.request, urllib.parse
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.settings import LAT, LON, TIMEZONE as TZ
VARS = ["temperature_2m", "apparent_temperature", "precipitation", "rain",
        "cloud_cover", "wind_speed_10m", "weather_code"]
OUT = Path(__file__).resolve().parents[1] / "data" / "external"

def get(url, params, tries=8):
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(q, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            wait = 3 * (i + 1); print(f"  retry {i+1} ({e}); sleeping {wait}s", file=sys.stderr); time.sleep(wait)
    raise RuntimeError("failed: " + q)

def chunks(start, end, months=6):
    s = pd.Timestamp(start)
    while s <= pd.Timestamp(end):
        e = min(s + pd.DateOffset(months=months) - pd.Timedelta(days=1), pd.Timestamp(end))
        yield s.date().isoformat(), e.date().isoformat(); s = e + pd.Timedelta(days=1)

def fetch(kind, start, end):
    frames = []
    for a, b in chunks(start, end):
        print(kind, a, b, file=sys.stderr)
        if kind == "actual":
            d = get("https://archive-api.open-meteo.com/v1/archive",
                    dict(latitude=LAT, longitude=LON, start_date=a, end_date=b,
                         hourly=",".join(VARS), timezone=TZ))
        else:
            d = get("https://previous-runs-api.open-meteo.com/v1/forecast",
                    dict(latitude=LAT, longitude=LON, start_date=a, end_date=b,
                         hourly=",".join(v + "_previous_day1" for v in VARS), timezone=TZ))
        frames.append(pd.DataFrame(d["hourly"]))
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.replace("_previous_day1", "") for c in df.columns]
    df["time"] = pd.to_datetime(df["time"])
    return df

def daily(h):
    h = h.copy(); h["date"] = h.time.dt.normalize()
    day = h[(h.time.dt.hour >= 8) & (h.time.dt.hour <= 22)]          # waking hours
    g = day.groupby("date")
    out = pd.DataFrame({
        "temp_mean": g.temperature_2m.mean(),
        "temp_max": h.groupby("date").temperature_2m.max(),
        "feels_mean": g.apparent_temperature.mean(),
        "precip_mm": h.groupby("date").precipitation.sum(min_count=1),
        "precip_day_mm": g.precipitation.sum(min_count=1),
        "rain_hours": g.precipitation.apply(lambda s: (s >= 0.1).sum() if s.notna().any() else float("nan")),
        "cloud_mean": g.cloud_cover.mean(),
        "wind_max": g.wind_speed_10m.max(),
        "weather_code_max": g.weather_code.max(),
    })
    return out

def daylight(start, end):
    d = get("https://archive-api.open-meteo.com/v1/archive",
            dict(latitude=LAT, longitude=LON, start_date=start, end_date=end, daily="daylight_duration,sunset", timezone=TZ))
    json.dump(d, open(OUT / "daylight.json", "w"))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    kind, start, end = sys.argv[1], sys.argv[2], sys.argv[3]
    if kind == "actual": daylight(start, end)
    h = fetch(kind, start, end)
    h.to_csv(OUT / f"{kind}_hourly.csv", index=False)
    daily(h).to_csv(OUT / f"{kind}_daily.csv")
    print("saved", kind, len(h), "hours")
