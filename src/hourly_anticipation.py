"""Anticipation test: on days when the forecast said rain, are my MORNING steps lower
even when the morning itself stayed dry? If yes → I react to the forecast, not to the rain."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from config import settings as S
from src import style; from src.style import BLUE, ORANGE, INK2
from src.build_daily import load_records, dedup_steps
style.apply(); RNG = np.random.default_rng(210)

st = dedup_steps(load_records("steps"))
st = st[(st.start >= S.STUDY_START) & (st.start < pd.Timestamp(S.STUDY_END) + pd.Timedelta(days=1))]
st["date"] = st.start.dt.normalize(); st["hour"] = st.start.dt.hour
hourly = st.groupby(["date", "hour"]).value.sum().unstack(fill_value=0).reindex(columns=range(24), fill_value=0)

w = pd.read_csv(ROOT / "data/external/actual_hourly.csv", parse_dates=["time"])
w["date"] = w.time.dt.normalize(); w["hour"] = w.time.dt.hour
morning_wet = w[(w.hour >= 7) & (w.hour <= 12)].groupby("date").precipitation.sum() >= 0.2

d = pd.read_csv(ROOT / "data/processed/daily.csv", parse_dates=["date"], index_col="date")
d = d[~d.low_carry]
d["morning_steps"] = hourly.loc[:, 7:12].sum(axis=1).reindex(d.index)
d["morning_wet"] = morning_wet.reindex(d.index)
dry_am = d[d.morning_wet == False].copy()
dry_am["fc_rain_log"] = np.log1p(dry_am.fc_precip_day_mm)
dry_am["dow"] = dry_am.index.day_name().str[:3]
dry_am["log_am"] = np.log1p(dry_am.morning_steps)

m = smf.ols("log_am ~ fc_rain + C(dow) + holiday + C(term) + new_phone", dry_am.assign(fc_rain=dry_am.fc_rain.astype(bool))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
b = m.params["fc_rain[T.True]"]; lo, hi = m.conf_int().loc["fc_rain[T.True]"]
fcr = dry_am[dry_am.fc_rain == True]; fcd = dry_am[dry_am.fc_rain == False]
res = dict(n_dry_mornings=int(len(dry_am)), n_fc_rain=int(len(fcr)), n_fc_dry=int(len(fcd)),
           median_am_fc_rain=float(fcr.morning_steps.median()), median_am_fc_dry=float(fcd.morning_steps.median()),
           effect_pct=float(100 * (np.exp(b) - 1)), ci_pct=[float(100 * (np.exp(lo) - 1)), float(100 * (np.exp(hi) - 1))],
           p=float(m.pvalues["fc_rain[T.True]"]))

# hourly profile figure on dry-morning days
prof_r = hourly.reindex(fcr.index).mean(); prof_d = hourly.reindex(fcd.index).mean()
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.axvspan(6.5, 12.5, color="#eef4fc", zorder=0); ax.text(9.5, 640, "morning (07–12)\nstill dry on all these days", ha="center", fontsize=8.5, color=INK2)
ax.plot(prof_d.index, prof_d.values, color=BLUE, lw=2, label=f"Forecast: dry (n={len(fcd)})")
ax.plot(prof_r.index, prof_r.values, color=ORANGE, lw=2, label=f"Forecast: rain (n={len(fcr)})")
ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 3)])
ax.set_ylabel("mean steps per hour"); ax.legend(loc="upper left")
ax.set_title("Do I stay in before the rain even starts?", pad=22)
style.subtitle(ax, "Hourly step profile on days whose morning (07–12) was dry, split by the forecast issued the day before")
fig.savefig(ROOT / "figures/07_anticipation_hourly.png"); plt.close(fig)

hourly.to_csv(ROOT / "data/processed/hourly_steps.csv")
json.dump(res, open(ROOT / "results/anticipation.json", "w"), indent=2)
print(res)
