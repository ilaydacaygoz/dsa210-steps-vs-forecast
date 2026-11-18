"""Merge steps, weather (forecast + actual), daylight and calendar into one daily table."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, holidays
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from config import settings as S

def load_records(name):
    df = pd.read_csv(ROOT / "data/interim" / f"{name}_records.csv")
    for c in ("start", "end"):
        df[c] = pd.to_datetime(df[c].str[:19])          # export already in local time (+0300)
    return df

def dedup_steps(s):
    """Two iPhones overlap on the handover day (Feb 2026). Clip any record that overlaps an
    earlier one and scale its count by the non-overlapping share, so no step is counted twice."""
    s = s.sort_values("start").reset_index(drop=True)
    s["value"] = s["value"].astype(float)
    last_end = pd.Timestamp.min; vals = []
    for st, en, v in zip(s.start, s.end, s.value):
        dur = (en - st).total_seconds()
        if st < last_end and dur > 0:
            keep = max(0.0, (en - max(st, last_end)).total_seconds()) / dur
            v *= keep
        vals.append(v); last_end = max(last_end, en)
    s["value"] = vals
    return s

def daily_sum(df, col):
    return df.groupby(df.start.dt.normalize())["value"].sum().rename(col)

def main():
    steps = dedup_steps(load_records("steps"))
    d = pd.concat(axis=1, sort=True, objs=[daily_sum(steps, "steps"),
                   daily_sum(load_records("distance"), "distance_km"),
                   daily_sum(load_records("flights"), "flights")])
    d = d.reindex(pd.date_range(pd.Timestamp(S.STUDY_START) - pd.Timedelta(days=14), S.STUDY_END, name="date"))  # +14 d warm-up for lags
    d["steps_missing"] = d.steps.isna()
    d["low_carry"] = d.steps < S.LOW_STEP_THRESHOLD


    act = pd.read_csv(ROOT / "data/external/actual_daily.csv", parse_dates=["date"]).set_index("date")
    fc = pd.read_csv(ROOT / "data/external/forecast_daily.csv", parse_dates=["date"]).set_index("date")
    d = d.join(act.add_prefix("act_")).join(fc.add_prefix("fc_"))

    dl = json.load(open(ROOT / "data/external/daylight.json"))["daily"]
    dl = pd.DataFrame({"date": pd.to_datetime(dl["time"]), "daylight_h": np.array(dl["daylight_duration"]) / 3600,
                       "sunset_h": [int(t[11:13]) + int(t[14:16]) / 60 for t in dl["sunset"]]}).set_index("date")
    d = d.join(dl)

    # rain flags + the key "surprise" variables
    d["act_rain"] = d.act_precip_day_mm >= S.RAIN_DAY_MM
    d["fc_rain"] = (d.fc_precip_day_mm >= S.RAIN_DAY_MM).where(d.fc_precip_day_mm.notna())
    d["rain_surprise_mm"] = d.act_precip_day_mm - d.fc_precip_day_mm
    d["temp_surprise_c"] = d.act_temp_mean - d.fc_temp_mean
    def scen(r):
        if pd.isna(r.fc_rain): return np.nan
        return {(True, True): "forecast rain · it rained", (True, False): "forecast rain · stayed dry",
                (False, True): "forecast dry · it rained", (False, False): "forecast dry · stayed dry"}[(bool(r.fc_rain), bool(r.act_rain))]
    d["scenario"] = d.apply(scen, axis=1)

    # calendar
    tr = holidays.Turkey(years=range(2025, 2027))
    d["weekday"] = d.index.dayofweek; d["weekend"] = d.weekday >= 5
    d["holiday"] = [x.date() in tr for x in d.index]
    d["day_off"] = d.weekend | d.holiday
    d["month"] = d.index.month; d["year"] = d.index.year
    d["new_phone"] = d.index >= S.NEW_PHONE_DATE
    cal = pd.read_csv(ROOT / "config/academic_calendar.csv", parse_dates=["start", "end"])
    d["term"] = "break"
    for _, r in cal.iterrows():
        d.loc[(d.index >= r.start) & (d.index <= r.end), "term"] = r.period   # later rows override (exams inside classes)
    d["steps_lag1"] = d.steps.shift(1); d["steps_lag7"] = d.steps.shift(7)
    d["steps_roll7"] = d.steps.shift(1).rolling(7, min_periods=4).mean()

    d = d.loc[S.STUDY_START:S.STUDY_END]
    out = ROOT / "data/processed/daily.csv"; d.to_csv(out)
    print(d.shape, "→", out)
    print(d[["steps", "act_temp_mean", "fc_precip_day_mm"]].describe().round(1))
    print(d.term.value_counts()); print(d.scenario.value_counts())

if __name__ == "__main__":
    main()
