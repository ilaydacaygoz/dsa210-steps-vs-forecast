"""Predict TOMORROW's steps using only what I know tonight (incl. the forecast).
Ablation: no weather vs forecast weather vs actual weather (an 'oracle' I could never have).
Walk-forward validation: train on the past, predict the next 30 days, roll forward."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import lightgbm as lgb, shap
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src import style; from src.style import BLUE, ORANGE, AQUA, GRAY, INK2
style.apply(); np.random.seed(210)

d = pd.read_csv(ROOT / "data/processed/daily.csv", parse_dates=["date"], index_col="date")
d["dow"] = d.index.dayofweek
for k in range(7): d[f"dow_{k}"] = (d.dow == k).astype(int)
d["midterms"] = (d.term == "midterms").astype(int); d["finals"] = (d.term == "finals").astype(int); d["brk"] = (d.term == "break").astype(int)
d["holiday"] = d.holiday.astype(int); d["new_phone"] = d.new_phone.astype(int)
d["log_lag1"] = np.log(d.steps_lag1); d["log_roll7"] = np.log(d.steps_roll7); d["log_lag7"] = np.log(d.steps_lag7)
for p in ("fc", "act"):
    d[f"{p}_rain_log"] = np.log1p(d[f"{p}_precip_day_mm"])
    d[f"{p}_temp_sq"] = (d[f"{p}_temp_mean"] - 15) ** 2
d["y"] = np.log(d.steps)
d = d.dropna(subset=["log_lag1", "log_roll7", "log_lag7"])

BASE = [f"dow_{k}" for k in range(7)] + ["holiday", "midterms", "finals", "brk", "new_phone", "log_lag1", "log_roll7", "log_lag7"]
W = lambda p: [f"{p}_rain_log", f"{p}_rain_hours", f"{p}_temp_mean", f"{p}_temp_sq", f"{p}_wind_max", f"{p}_cloud_mean"]
SETS = {"No weather": BASE, "Forecast weather": BASE + W("fc"), "Actual weather (oracle)": BASE + W("act")}

def walk_forward(model_fn, cols, start=180, step=30):
    preds = pd.Series(index=d.index, dtype=float)
    for t in range(start, len(d), step):
        tr, te = d.iloc[:t], d.iloc[t:t + step]
        m = model_fn(); m.fit(tr[cols], tr.y); preds.iloc[t:t + step] = m.predict(te[cols])
    return preds

ridge = lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))
gbm = lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=15,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, random_state=210)
test = d.index[180:]
yt = d.loc[test, "steps"]
res = {}
def score(name, pred_steps):
    e = (yt - pred_steps.loc[test]).abs()
    res[name] = dict(MAE=float(e.mean()), MedAE=float(e.median()), MAPE_median=float((e / yt).median() * 100))
score("Baseline: yesterday", d.steps_lag1)
score("Baseline: last-7-day mean", d.steps_roll7)
score("Baseline: same weekday last week", d.steps_lag7)
preds = {}
for mname, fn in (("Ridge", ridge), ("LightGBM", gbm)):
    for sname, cols in SETS.items():
        p = np.exp(walk_forward(fn, cols)); preds[(mname, sname)] = p; score(f"{mname} · {sname}", p)

# paired bootstrap: does the forecast beat no-weather? (block bootstrap over weeks)
def paired(a, b, B=5000):
    ea = (yt - preds[a].loc[test]).abs().values; eb = (yt - preds[b].loc[test]).abs().values
    diff = ea - eb; n = len(diff); L = 7; out = []
    rng = np.random.default_rng(210)
    for _ in range(B):
        s = np.concatenate([np.arange(k, k + L) for k in rng.integers(0, n - L, n // L + 1)])[:n]
        out.append(diff[s].mean())
    return dict(mean_diff=float(diff.mean()), ci=[float(x) for x in np.percentile(out, [2.5, 97.5])], p_better=float((np.array(out) < 0).mean()))
cmp = {"Ridge: forecast vs no weather": paired(("Ridge", "Forecast weather"), ("Ridge", "No weather")),
       "Ridge: forecast vs actual": paired(("Ridge", "Forecast weather"), ("Ridge", "Actual weather (oracle)")),
       "LightGBM: forecast vs no weather": paired(("LightGBM", "Forecast weather"), ("LightGBM", "No weather"))}

# SHAP on final LightGBM (forecast) trained on everything
cols = SETS["Forecast weather"]; m = gbm().fit(d[cols], d.y)
sv = shap.TreeExplainer(m).shap_values(d[cols])
imp = pd.Series(np.abs(sv).mean(0), index=cols)
nice = {"log_lag1": "steps yesterday", "log_roll7": "7-day avg steps", "log_lag7": "same weekday last week",
        "fc_rain_log": "forecast rain (mm)", "fc_rain_hours": "forecast rain hours", "fc_temp_mean": "forecast temperature",
        "fc_temp_sq": "forecast temp (distance from 15°C)", "fc_wind_max": "forecast wind", "fc_cloud_mean": "forecast cloud",
        "midterms": "midterm weeks", "finals": "final-exam weeks", "brk": "break", "holiday": "public holiday", "new_phone": "new iPhone"}
imp.index = [nice.get(i, i.replace("dow_", "weekday ")) for i in imp.index]
dowsum = imp[imp.index.str.startswith("weekday")].sum(); imp = imp[~imp.index.str.startswith("weekday")]; imp["weekday (all 7)"] = dowsum
imp = imp.sort_values().tail(10)

# Figures
tbl = pd.DataFrame(res).T.sort_values("MAE")
fig, ax = plt.subplots(figsize=(8.5, 4.2))
c = [ORANGE if "Forecast" in i else (AQUA if "oracle" in i else (GRAY if "Baseline" in i else BLUE)) for i in tbl.index]
ax.barh(tbl.index[::-1], tbl.MAE[::-1], color=c[::-1], height=0.6)
for i, v in enumerate(tbl.MAE[::-1]): ax.text(v + 30, i, f"{v:,.0f}", va="center", fontsize=8.5, color=INK2)
ax.set_xlabel("mean absolute error (steps/day) — lower is better"); ax.grid(axis="y", visible=False)
ax.set_title("Can tonight's forecast predict tomorrow's steps?", pad=22)
style.subtitle(ax, f"Walk-forward test on the last {len(test)} days · orange = forecast · green = actual weather (oracle) · gray = naive")
fig.savefig(ROOT / "figures/08_model_comparison.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(imp.index, imp.values, color=[ORANGE if "forecast" in i else BLUE for i in imp.index], height=0.6)
ax.set_xlabel("mean |SHAP| (impact on log-steps prediction)"); ax.grid(axis="y", visible=False)
ax.set_title("What the model listens to", pad=22); style.subtitle(ax, "LightGBM with forecast features · orange = forecast weather")
fig.savefig(ROOT / "figures/09_shap_importance.png"); plt.close(fig)

best = preds[("Ridge", "Forecast weather")]
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(test, yt, color="#9ec5f4", lw=1.2, label="actual steps")
ax.plot(test, best.loc[test], color=ORANGE, lw=2, label="predicted the night before (Ridge + forecast)")
import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_ylabel("steps"); ax.legend(loc="upper left", ncol=2)
ax.set_title("Predicted the night before vs what I actually walked", pad=22)
style.subtitle(ax, "Out-of-sample: each month predicted by a model trained only on earlier days")
fig.savefig(ROOT / "figures/10_prediction_vs_actual.png"); plt.close(fig)

R = json.load(open(ROOT / "results/stats.json"))
R["model"] = dict(n_test_days=int(len(test)), test_start=str(test[0].date()), scores=res, comparisons=cmp, shap_top=imp.sort_values(ascending=False).round(4).to_dict())
json.dump(R, open(ROOT / "results/stats.json", "w"), indent=2, ensure_ascii=False)
print(tbl.round(0)); print(json.dumps(cmp, indent=1)); print(imp)
