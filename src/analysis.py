"""EDA + hypothesis tests. Writes figures/*.png and results/stats.json."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.dates as mdates
import statsmodels.formula.api as smf
from scipy import stats
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src import style; from src.style import BLUE, ORANGE, AQUA, GRAY, INK, INK2
style.apply(); FIG = ROOT / "figures"; RNG = np.random.default_rng(210)
R = {}

d = pd.read_csv(ROOT / "data/processed/daily.csv", parse_dates=["date"], index_col="date")
d["log_steps"] = np.log(d.steps)
d["fc_rain_log"] = np.log1p(d.fc_precip_day_mm); d["act_rain_log"] = np.log1p(d.act_precip_day_mm)
d["dow"] = d.index.day_name().str[:3]
d["temp_c"] = d.fc_temp_mean - d.fc_temp_mean.mean()
for t, c in (("midterms", "midterms"), ("finals", "finals"), ("break", "brk")): d[c] = (d.term == t).astype(int)
d["exam"] = d.midterms | d.finals
a = d[~d.low_carry].copy()                         # analysis set: phone carried
R["n_days"] = int(len(d)); R["n_analysis"] = int(len(a)); R["n_low_carry"] = int(d.low_carry.sum())
R["median_steps"] = float(d.steps.median()); R["mean_steps"] = float(d.steps.mean())
R["scenario_counts"] = d.scenario.value_counts().to_dict()
R["rain_days_actual"] = int(d.act_rain.sum()); R["rain_days_forecast"] = int(d.fc_rain.sum())
R["rain_forecast_accuracy"] = float((d.fc_rain == d.act_rain).mean())

CTRL = "C(dow) + holiday + midterms + finals + brk + new_phone + temp_c + I(temp_c**2)"   # reference period = classes
def ols(f, data=a):
    return smf.ols(f, data).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
def pct(b): return 100 * (np.exp(b) - 1)

# ---------- Fig 1: the year at a glance ----------
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.bar(d.index, d.steps, width=1.0, color="#b7d3f6", label="Daily steps")
ax.plot(d.index, d.steps.rolling(7, center=True).mean(), color=BLUE, lw=2, label="7-day average")
rain = d[d.act_rain]
ax.scatter(rain.index, np.full(len(rain), -900), marker="|", s=40, color=ORANGE, label="Rainy day (≥1 mm)")
ax.axvline(pd.Timestamp("2026-02-22"), color=GRAY, lw=1, ls="--"); ax.text(pd.Timestamp("2026-02-24"), d.steps.max()*0.78, "new iPhone", color=INK2, fontsize=8.5)
ax.set_ylim(-1800, None); ax.set_ylabel("steps"); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_title("One year of my steps (Nov 2025 – Nov 2026)", pad=22)
style.subtitle(ax, f"Median {d.steps.median():,.0f} steps/day · {int(d.act_rain.sum())} rainy days marked below the axis")
ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.0)); fig.savefig(FIG / "01_year_overview.png"); plt.close(fig)

# ---------- Fig 2: weekly rhythm ----------
order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
med = a.groupby("dow").steps.median().reindex(order)
ax.bar(order, med, color=[BLUE]*5 + [AQUA]*2, width=0.62)
for i, v in enumerate(med): ax.text(i, v + 120, f"{v:,.0f}", ha="center", fontsize=8.5, color=INK2)
ax.set_title("My weekly rhythm", pad=22); style.subtitle(ax, "Median steps by weekday · weekend in green")
ax.set_ylabel("median steps"); fig.savefig(FIG / "02_weekday.png"); plt.close(fig)
R["weekday_median"] = med.round(0).to_dict()

# ---------- H1: does actual rain reduce steps? ----------
wet, dry = a[a.act_rain].steps, a[~a.act_rain].steps
mw = stats.mannwhitneyu(wet, dry, alternative="less")
m1 = ols(f"log_steps ~ act_rain + {CTRL}")
R["H1"] = dict(median_rainy=float(wet.median()), median_dry=float(dry.median()), n_rainy=int(len(wet)), n_dry=int(len(dry)),
               mannwhitney_p=float(mw.pvalue), effect_pct=float(pct(m1.params["act_rain[T.True]"])),
               ci_pct=[float(pct(x)) for x in m1.conf_int().loc["act_rain[T.True]"]], p=float(m1.pvalues["act_rain[T.True]"]))

# ---------- H2: forecast vs actual ----------
f = a.dropna(subset=["fc_rain_log", "act_rain_log"])
mF = ols(f"log_steps ~ fc_rain_log + {CTRL}", f); mA = ols(f"log_steps ~ act_rain_log + {CTRL}", f)
mB = ols(f"log_steps ~ fc_rain_log + act_rain_log + {CTRL}", f); m0 = ols(f"log_steps ~ {CTRL}", f)
# moving-block bootstrap of the coefficient difference (keeps weekly autocorrelation)
def block_boot(df, B=2000, L=7):
    n = len(df); idx = np.arange(n); out = []
    for _ in range(B):
        starts = RNG.integers(0, n - L, size=n // L + 1)
        s = np.concatenate([idx[k:k+L] for k in starts])[:n]
        r = smf.ols(f"log_steps ~ fc_rain_log + act_rain_log + {CTRL}", df.iloc[s]).fit()
        out.append((r.params["fc_rain_log"], r.params["act_rain_log"]))
    return np.array(out)
bb = block_boot(f.reset_index(drop=True))
diff = bb[:, 0] - bb[:, 1]
R["H2"] = dict(
    r2_controls=float(m0.rsquared), r2_forecast=float(mF.rsquared), r2_actual=float(mA.rsquared), r2_both=float(mB.rsquared),
    aic_forecast=float(mF.aic), aic_actual=float(mA.aic),
    beta_fc_alone=float(mF.params["fc_rain_log"]), p_fc_alone=float(mF.pvalues["fc_rain_log"]),
    beta_act_alone=float(mA.params["act_rain_log"]), p_act_alone=float(mA.pvalues["act_rain_log"]),
    beta_fc_both=float(mB.params["fc_rain_log"]), p_fc_both=float(mB.pvalues["fc_rain_log"]),
    beta_act_both=float(mB.params["act_rain_log"]), p_act_both=float(mB.pvalues["act_rain_log"]),
    boot_ci_fc=[float(x) for x in np.percentile(bb[:, 0], [2.5, 97.5])],
    boot_ci_act=[float(x) for x in np.percentile(bb[:, 1], [2.5, 97.5])],
    boot_diff_ci=[float(x) for x in np.percentile(diff, [2.5, 97.5])],
    boot_p_fc_more_negative=float((diff < 0).mean()),
    pct_per_doubling_fc=float(pct(mF.params["fc_rain_log"] * np.log(2))),
    pct_10mm_fc=float(pct(mF.params["fc_rain_log"] * np.log1p(10))),
    pct_10mm_act=float(pct(mA.params["act_rain_log"] * np.log1p(10))))
R["H2"]["hac_ci"] = {"fc_alone": list(mF.conf_int().loc["fc_rain_log"]), "act_alone": list(mA.conf_int().loc["act_rain_log"]),
                     "fc_both": list(mB.conf_int().loc["fc_rain_log"]), "act_both": list(mB.conf_int().loc["act_rain_log"])}
corr = f[["fc_rain_log", "act_rain_log"]].corr().iloc[0, 1]; R["H2"]["fc_act_corr"] = float(corr)

# Fig 3: scenario chart (median + bootstrap CI, n labels)
scen = ["forecast dry · stayed dry", "forecast dry · it rained", "forecast rain · it rained", "forecast rain · stayed dry"]
rows = []
for s_ in scen:
    v = a[a.scenario == s_].steps.values
    if len(v) == 0: continue
    bm = [np.median(RNG.choice(v, len(v))) for _ in range(2000)]
    rows.append((s_, np.median(v), *np.percentile(bm, [2.5, 97.5]), len(v)))
sc = pd.DataFrame(rows, columns=["scenario", "median", "lo", "hi", "n"])
R["scenarios"] = sc.round(0).to_dict("records")
fig, ax = plt.subplots(figsize=(8.5, 3.8))
cols = [BLUE, ORANGE, ORANGE, BLUE]
ylab = [s.replace(" · ", "\n") for s in sc.scenario]
for i, r in sc.iterrows():
    c = ORANGE if "forecast rain" in r.scenario else BLUE
    ax.errorbar(r["median"], i, xerr=[[r["median"] - r.lo], [r.hi - r["median"]]], fmt="o", color=c, ms=9, lw=2, capsize=0)
    ax.text(r.hi + 150, i, f"{r['median']:,.0f}  (n={int(r.n)})", va="center", fontsize=9, color=INK2)
ax.set_yticks(range(len(sc))); ax.set_yticklabels(ylab); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("median steps (95% bootstrap CI)"); ax.set_xlim(0, sc.hi.max() * 1.35)
ax.set_title("What the forecast said vs what happened", pad=22)
style.subtitle(ax, "Orange = the app forecast rain the day before · n=6 'false alarm' days → wide interval")
fig.savefig(FIG / "03_forecast_scenarios.png"); plt.close(fig)

# Fig 4: coefficient comparison (the core result)
fig, ax = plt.subplots(figsize=(8, 3.2))
lab = ["Forecast rain\n(alone)", "Actual rain\n(alone)", "Forecast rain\n(both in model)", "Actual rain\n(both in model)"]
mods = [(mF, "fc_rain_log", ORANGE), (mA, "act_rain_log", BLUE), (mB, "fc_rain_log", ORANGE), (mB, "act_rain_log", BLUE)]
for i, (m, k, c) in enumerate(mods):
    lo, hi = m.conf_int().loc[k]; b = m.params[k]
    ax.errorbar(pct(b * np.log1p(10)), i, xerr=[[pct(b*np.log1p(10)) - pct(lo*np.log1p(10))], [pct(hi*np.log1p(10)) - pct(b*np.log1p(10))]],
                fmt="o", color=c, ms=9, lw=2, mfc=c if i < 2 else "white", mew=2)
ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(4)); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set_xlabel("% change in steps on a 10 mm rain day (95% CI, HAC)")
ax.set_title("Forecast or reality: which rain moves my steps?", pad=22)
style.subtitle(ax, "Controls: weekday, holiday, term, phone, temperature · hollow = both rain measures in one model")
fig.savefig(FIG / "04_forecast_vs_actual.png"); plt.close(fig)

# ---------- H3: calendar vs weather — variance decomposition (Shapley R²) ----------
groups = {"Calendar": ["C(dow)", "holiday", "midterms", "finals", "brk"], "Weather (forecast)": ["fc_rain_log", "temp_c", "I(temp_c**2)", "fc_wind_max"],
          "Device": ["new_phone"]}
from itertools import combinations
from math import factorial
names = list(groups); G = len(names)
def r2(sub):
    if not sub: return 0.0
    terms = sum((groups[g] for g in sub), [])
    return smf.ols("log_steps ~ " + " + ".join(terms), f).fit().rsquared
cache = {}
def R2(s):
    k = tuple(sorted(s)); cache.setdefault(k, r2(list(k))); return cache[k]
shap_r2 = {}
for g in names:
    others = [x for x in names if x != g]; v = 0
    for k in range(len(others) + 1):
        for S in combinations(others, k):
            w = factorial(len(S)) * factorial(G - len(S) - 1) / factorial(G)
            v += w * (R2(list(S) + [g]) - R2(list(S)))
    shap_r2[g] = v
R["H3"] = dict(shapley_r2={k: float(v) for k, v in shap_r2.items()}, total_r2=float(R2(names)))
# F-tests: does each block add explanatory power over the others?
full = smf.ols("log_steps ~ " + " + ".join(sum(groups.values(), [])), f).fit()
for g in names:
    red = smf.ols("log_steps ~ " + " + ".join(sum((groups[x] for x in names if x != g), [])), f).fit()
    F, p, _ = full.compare_f_test(red); R["H3"][f"F_{g}"] = float(F); R["H3"][f"p_{g}"] = float(p)

fig, ax = plt.subplots(figsize=(7.5, 2.8))
vals = pd.Series(shap_r2).sort_values()
ax.barh(vals.index, vals.values * 100, color=[GRAY if "Device" in i else (BLUE if "Calendar" in i else ORANGE) for i in vals.index], height=0.55)
for i, v in enumerate(vals.values): ax.text(v * 100 + 0.3, i, f"{v*100:.1f}%", va="center", fontsize=9, color=INK2)
ax.set_xlabel("share of day-to-day variance explained (Shapley R², %)"); ax.grid(axis="y", visible=False)
top = vals.index[-1]
ax.set_title(f"{top} explains the most", pad=22)
style.subtitle(ax, f"Together they explain {R2(names)*100:.0f}% of the variation in log steps — the rest is life")
fig.savefig(FIG / "05_what_explains_steps.png"); plt.close(fig)

# ---------- Temperature shape ----------
bins = pd.cut(a.act_temp_mean, [-5, 5, 10, 15, 20, 25, 35], labels=["<5", "5–10", "10–15", "15–20", "20–25", ">25"])
tb = a.groupby(bins, observed=True).steps.agg(["median", "size"])
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.bar(tb.index.astype(str), tb["median"], color=BLUE, width=0.62)
for i, (m_, n_) in enumerate(zip(tb["median"], tb["size"])): ax.text(i, m_ + 120, f"{m_:,.0f}\nn={n_}", ha="center", fontsize=8.5, color=INK2)
ax.set_xlabel("mean daytime temperature (°C)"); ax.set_ylabel("median steps"); ax.set_ylim(0, tb["median"].max() * 1.25)
ax.set_title("Is there a 'comfortable' temperature for walking?", pad=22); style.subtitle(ax, "Median steps by actual daytime temperature")
fig.savefig(FIG / "06_temperature.png"); plt.close(fig)
mT = ols(f"log_steps ~ fc_rain_log + {CTRL}", f)
R["temperature"] = dict(bins=tb.reset_index().astype({"act_temp_mean": str}).to_dict("records"),
                        b_lin=float(mT.params["temp_c"]), p_lin=float(mT.pvalues["temp_c"]),
                        b_quad=float(mT.params["I(temp_c ** 2)"]), p_quad=float(mT.pvalues["I(temp_c ** 2)"]))
if mT.params["I(temp_c ** 2)"] < 0:
    R["temperature"]["optimum_c"] = float(d.fc_temp_mean.mean() - mT.params["temp_c"] / (2 * mT.params["I(temp_c ** 2)"]))

# ---------- Robustness ----------
rob = {}
rob["include_low_carry"] = float(smf.ols(f"np.log(steps) ~ fc_rain_log + act_rain_log + {CTRL}", d.assign(dow=d.dow)).fit(cov_type="HAC", cov_kwds={"maxlags": 7}).params["fc_rain_log"])
rob["binary_rain_fc_alone_pct"] = float(pct(ols(f"log_steps ~ fc_rain + {CTRL}", f.assign(fc_rain=f.fc_rain.astype(bool))).params["fc_rain[T.True]"]))
rob["binary_rain_act_alone_pct"] = float(pct(ols(f"log_steps ~ act_rain + {CTRL}", f).params["act_rain[T.True]"]))
rob["rain_hours_fc_beta"] = float(ols(f"log_steps ~ fc_rain_hours + {CTRL}", f).params["fc_rain_hours"])
rob["rain_hours_act_beta"] = float(ols(f"log_steps ~ act_rain_hours + {CTRL}", f).params["act_rain_hours"])
rob["new_phone_effect_pct"] = float(pct(m0.params["new_phone[T.True]"])); rob["new_phone_p"] = float(m0.pvalues["new_phone[T.True]"])
# permutation test: shuffle forecast rain within (month) blocks
obs = mF.params["fc_rain_log"]; perm = []
for _ in range(1000):
    g = f.copy(); g["fc_rain_log"] = g.groupby(g.index.month).fc_rain_log.transform(lambda s: RNG.permutation(s.values))
    perm.append(smf.ols(f"log_steps ~ fc_rain_log + {CTRL}", g).fit().params["fc_rain_log"])
rob["perm_p_forecast"] = float((np.array(perm) <= obs).mean())
R["robustness"] = rob

# ---------- H4: exam periods (from my own exam schedule) ----------
mE = ols(f"log_steps ~ fc_rain_log + {CTRL}", f)
H4 = {"n_days": a.term.value_counts().to_dict(), "median_steps": a.groupby("term").steps.median().round(0).to_dict()}
for k in ("midterms", "finals", "brk"):
    lo, hi = mE.conf_int().loc[k]
    H4[k] = dict(pct=float(pct(mE.params[k])), ci=[float(pct(lo)), float(pct(hi))], p=float(mE.pvalues[k]))
# exam vs classes on weekdays only — the cleanest raw comparison
wk = a[(a.weekday < 5) & ~a.holiday]
H4["weekday_median_exam"] = float(wk[wk.exam == 1].steps.median()); H4["weekday_median_classes"] = float(wk[wk.term == "classes"].steps.median())
# circular-shift permutation test: move the whole exam calendar to random other dates (keeps period lengths)
mX = smf.ols(f"log_steps ~ exam + fc_rain_log + C(dow) + holiday + brk + new_phone + temp_c + I(temp_c**2)", f).fit()
obs = mX.params["exam"]; null = []
for _ in range(1000):
    sh = RNG.integers(30, len(f) - 30)
    g = f.copy(); g["exam"] = np.roll(f.exam.values, sh)
    null.append(smf.ols(f"log_steps ~ exam + fc_rain_log + C(dow) + holiday + brk + new_phone + temp_c + I(temp_c**2)", g).fit().params["exam"])
null = np.array(null)
H4["exam_combined_pct"] = float(pct(obs)); H4["exam_perm_p_two_sided"] = float((np.abs(null) >= abs(obs)).mean())
H4["rain10_fc_pct"] = float(pct(mE.params["fc_rain_log"] * np.log1p(10)))
R["H4"] = H4

fig, ax = plt.subplots(figsize=(8.5, 3.4))
items = [("Midterm weeks", "midterms", BLUE), ("Final-exam weeks", "finals", BLUE), ("Breaks", "brk", GRAY)]
for i, (lab_, k_, c_) in enumerate(items):
    b_ = H4[k_]; ax.errorbar(b_["pct"], i, xerr=[[b_["pct"] - b_["ci"][0]], [b_["ci"][1] - b_["pct"]]], fmt="o", color=c_, ms=9, lw=2)
    ax.text(b_["ci"][1] + 2, i, f"{b_['pct']:+.0f}%  (n={H4['n_days'].get({'brk':'break'}.get(k_,k_),0)} days)", va="center", fontsize=9, color=INK2)
lo_, hi_ = mE.conf_int().loc["fc_rain_log"] * np.log1p(10)
ax.errorbar(H4["rain10_fc_pct"], 3, xerr=[[H4["rain10_fc_pct"] - pct(lo_)], [pct(hi_) - H4["rain10_fc_pct"]]], fmt="o", color=ORANGE, ms=9, lw=2)
ax.text(pct(hi_) + 2, 3, f"{H4['rain10_fc_pct']:+.0f}%  (for comparison)", va="center", fontsize=9, color=INK2)
ax.axvline(0, color=INK2, lw=1); ax.set_yticks(range(4)); ax.set_yticklabels([x[0] for x in items] + ["10 mm rain forecast"])
ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlim(None, max(H4[k]["ci"][1] for k in ("midterms","finals","brk")) + 35)
ax.set_xlabel("% change in steps vs a normal class-period day (95% CI, HAC)")
ax.set_title("Exam weeks vs a rainy forecast", pad=22)
style.subtitle(ax, "Same model: weekday, holiday, phone, temperature and forecast rain held constant")
fig.savefig(FIG / "11_exam_periods.png"); plt.close(fig)

ant = ROOT / "results/anticipation.json"
if ant.exists(): R["H2b_anticipation"] = json.load(open(ant))
# export a simple "what-if" model for the interactive page
wf = smf.ols("log_steps ~ C(dow) + fc_rain_log + temp_c + I(temp_c**2) + midterms + finals + brk", f).fit()
R["whatif"] = dict(params={k: float(v) for k, v in wf.params.items()}, temp_mean=float(d.fc_temp_mean.mean()),
                   smearing=float(np.mean(np.exp(wf.resid))))
json.dump(R, open(ROOT / "results/stats.json", "w"), indent=2, ensure_ascii=False, default=float)
print(json.dumps(R, indent=1, ensure_ascii=False, default=float))
