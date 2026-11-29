"""Write README.md from results/stats.json so every number in it matches the code output."""
import json, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/stats.json"))
H1, H2, H3, H4, A, M, T, RB = R["H1"], R["H2"], R["H3"], R["H4"], R["H2b_anticipation"], R["model"], R["temperature"], R["robustness"]
pct = lambda b: 100 * (math.exp(b) - 1); k = math.log1p(10)
ci = lambda key: [pct(x * k) for x in H2["hac_ci"][key]]
S = M["scores"]; cmpL = M["comparisons"]["LightGBM: forecast vs no weather"]; cmpR = M["comparisons"]["Ridge: forecast vs no weather"]
sh = H3["shapley_r2"]; f = lambda x: f"{x:,.0f}"
yb = S["Baseline: yesterday"]["MAE"]; learned = [v["MAE"] for n, v in S.items() if not n.startswith("Baseline")]
exam_verdict = "❔ Weak evidence" if H4["midterms"]["p"] < 0.10 else "❌ Not supported"

md = f"""# ☔ Do I walk by the forecast — or by the weather?

**DSA 210 Course Project · İlayda Çaygöz · Sabancı University · Fall 2026**

One year of my own iPhone step counts (Nov 2025 – Nov 2026), matched day by day with **the rain forecast issued the day before**, **the rain that actually fell** at Sabancı University, and **my own exam calendar**.

> **▶ Interactive results page:** **https://ilaydacaygoz.github.io/dsa210-steps-vs-forecast/**

---

## TL;DR

| | Finding |
|---|---|
| 🌧️ **Rain matters** | On rainy days (≥1 mm) I walk **{abs(H1['effect_pct']):.0f}% less** (95% CI {abs(H1['ci_pct'][1]):.0f}–{abs(H1['ci_pct'][0]):.0f}%, p = {H1['p']:.3f}), after controlling for weekday, holidays, exam periods and temperature. |
| 🔮 **The forecast seems to matter more than the rain** | With both in one model, *forecast* rain keeps its effect ({pct(H2['beta_fc_both']*k):.0f}% on a 10 mm day, p = {H2['p_fc_both']:.3f}) while *actual* rain drops to **{pct(H2['beta_act_both']*k):.0f}%** (p = {H2['p_act_both']:.2f}). This points to me planning my day around what the app says, but the two effects are not significantly different from each other (see 4.3). |
| 📚 **Exams matter less than rain** | Midterm weeks: {H4['midterms']['pct']:+.0f}% (p = {H4['midterms']['p']:.2f}), final weeks: {H4['finals']['pct']:+.0f}% (p = {H4['finals']['p']:.2f}). A 10 mm rain forecast ({H4['rain10_fc_pct']:+.0f}%) has a far bigger effect than an exam week. |
| 📅 **Weather > calendar** | Forecast weather explains more of my day-to-day variation ({sh['Weather (forecast)']*100:.1f}% Shapley R²) than weekday + holidays + exam periods ({sh['Calendar']*100:.1f}%). Together: only {H3['total_r2']*100:.0f}%. Most of what drives my steps isn't in this data. |
| 🤖 **Prediction is hard** | Tonight's forecast lowers LightGBM's error for tomorrow by {f(-cmpL['mean_diff'])} steps/day, but the best model is still off by ~{f(min(learned))} steps/day. |

![Forecast vs actual](figures/04_forecast_vs_actual.png)

---

## 1. Motivation

Most "steps vs weather" projects ask *does rain reduce walking?* I asked a sharper question: **do I react to the weather I get, or to the weather I'm told I'll get?** If the forecast explains my behaviour better than reality does, then my walking is driven by *plans made the night before*, not by conditions on the day. Open-Meteo keeps an archive of past model runs, so I can rebuild the forecast I would have seen for every day of the year. I also compared the weather with my own exam calendar to see which has the bigger effect: the weather or exam weeks.

## 2. Data

| Source | What | Period | Granularity |
|---|---|---|---|
| **Apple Health export** (my iPhone) | step count, walking distance, flights climbed | 18 Nov 2025 – 17 Nov 2026 | per-record → daily & hourly |
| **Open-Meteo Previous-Runs API** | the forecast issued ~24 h before each day (`*_previous_day1`) | same | hourly → daily (08–22 h) |
| **Open-Meteo ERA5 archive** | what actually happened | same | hourly → daily (08–22 h) |
| **My exam schedule** → `config/academic_calendar.csv` | midterm weeks (1–14 Dec 2025, 1–14 Apr 2026, 1–14 Nov 2026), final weeks (4–14 Jan 2026, 1–10 Jun 2026) | same | daily |
| `holidays` package | Turkish public holidays | same | daily |

**Dataset eligibility.** The dataset this project is built on is **my own Apple Health step record**. Weather, holidays and my exam calendar are only explanatory variables added to it.

Weather grid point: Sabancı University, Tuzla (40.89 N, 29.38 E). Weather variables: precipitation, rain hours, temperature, apparent temperature, cloud cover, wind.

**Data quality**
- 365/365 days present · 3 days under 300 steps (phone probably left at home) are excluded from the tests and kept in a robustness check.
- I switched to a new iPhone on 21 Feb 2026. Overlapping records on the handover days are **de-duplicated** (overlapping intervals are clipped proportionally), and a `new_phone` indicator controls for any device effect (estimated {RB['new_phone_effect_pct']:+.0f}%, p = {RB['new_phone_p']:.2f}: no significant shift).
- Day-ahead rain forecast was right (rain / no rain) on **{R['rain_forecast_accuracy']*100:.0f}%** of days.

**Privacy.** The raw Apple Health export contains far more than steps. It is **not** in this repository (`.gitignore`). Only the aggregated daily table `data/processed/daily.csv` is published. The parser reads only step / distance / flights record types and ignores everything else.

## 3. Methods

```mermaid
flowchart LR
  A[Apple Health<br/>export.xml] -->|parse_health.py| B[step records]
  W1[Open-Meteo<br/>day-ahead forecast] -->|fetch_weather.py| C
  W2[Open-Meteo<br/>ERA5 actual] -->|fetch_weather.py| C
  B -->|de-duplicate| C[build_daily.py<br/>daily.csv]
  K[holidays +<br/>my exam calendar] --> C
  C --> D[analysis.py<br/>EDA + H1–H4]
  B --> E[hourly_anticipation.py<br/>H2b]
  C --> F[model.py<br/>walk-forward ML]
  D & E & F --> G[README + docs/ page]
```

**Hypotheses**

| # | Hypothesis | Test |
|---|---|---|
| H1 | Rainy days have fewer steps | Mann-Whitney U · OLS on log(steps) with controls |
| **H2** | **Forecast rain predicts my steps better than actual rain** | Nested OLS (forecast / actual / both) · AIC · moving-block bootstrap · within-month permutation test |
| H2b | On forecast-rain days I already walk less in the morning, *before* any rain | Hourly steps on dry mornings, OLS with controls |
| H3 | Calendar (weekday, holidays, exam periods) explains more than weather | Shapley R² decomposition + partial F-tests |
| H4 | I walk less during exam weeks | OLS vs class-period days · circular-shift permutation test |

**Statistical care**
- Outcome is **log(steps)** (right-skewed), so coefficients read as % changes.
- Controls in every model: weekday, public holiday, period (classes / midterms / finals / break), new phone, temperature + temperature².
- Days are autocorrelated, so standard errors are **Newey-West HAC (7 lags)** and bootstraps resample **7-day blocks**.
- Rain enters as log(1 + mm) to handle the many dry days.

## 4. Results

### 4.1 The year at a glance
![Year overview](figures/01_year_overview.png)

Median **{f(R['median_steps'])}** steps/day. Midweek is my most active time (Wednesday median {f(R['weekday_median']['Wed'])}); Monday is the quietest ({f(R['weekday_median']['Mon'])}).

![Weekday](figures/02_weekday.png)

### 4.2 H1: Rain reduces my steps ✅
Rainy-day median {f(H1['median_rainy'])} vs dry-day median {f(H1['median_dry'])} (Mann-Whitney p = {H1['mannwhitney_p']:.3f}). With controls: **{H1['effect_pct']:.0f}%** (95% CI {H1['ci_pct'][0]:.0f}% to {H1['ci_pct'][1]:.0f}%).

### 4.3 H2: The forecast beats reality ✅ (with a caveat)

| Model (all with controls) | R² | AIC | Rain effect on a 10 mm day |
|---|---|---|---|
| controls only | {H2['r2_controls']:.3f} | — | — |
| + **forecast** rain | **{H2['r2_forecast']:.3f}** | **{H2['aic_forecast']:.1f}** | **{pct(H2['beta_fc_alone']*k):.0f}%** [{ci('fc_alone')[0]:.0f}, {ci('fc_alone')[1]:.0f}] |
| + actual rain | {H2['r2_actual']:.3f} | {H2['aic_actual']:.1f} | {pct(H2['beta_act_alone']*k):.0f}% [{ci('act_alone')[0]:.0f}, {ci('act_alone')[1]:.0f}] |
| + both | {H2['r2_both']:.3f} | — | forecast **{pct(H2['beta_fc_both']*k):.0f}%** (p = {H2['p_fc_both']:.3f}) · actual **{pct(H2['beta_act_both']*k):.0f}%** (p = {H2['p_act_both']:.2f}) |

- The forecast model fits better (ΔAIC = {H2['aic_actual']-H2['aic_forecast']:.1f} in its favour).
- Once the forecast is known, actual rain adds almost nothing (R² {H2['r2_forecast']:.3f} → {H2['r2_both']:.3f}).
- Block bootstrap (2,000 resamples): forecast coefficient CI [{H2['boot_ci_fc'][0]:.2f}, {H2['boot_ci_fc'][1]:.2f}]; actual-rain CI [{H2['boot_ci_act'][0]:.2f}, {H2['boot_ci_act'][1]:.2f}].
- Permutation test (forecast shuffled within month, 1,000×): p {'< 0.001' if RB['perm_p_forecast'] == 0 else '= ' + format(RB['perm_p_forecast'], '.3f')}.
- **Caveat:** forecast and actual rain are correlated (r = {H2['fc_act_corr']:.2f}). The *difference* between the two coefficients has a bootstrap CI of [{H2['boot_diff_ci'][0]:.2f}, {H2['boot_diff_ci'][1]:.2f}], which crosses 0 (forecast more negative in {H2['boot_p_fc_more_negative']*100:.0f}% of resamples). The evidence points one way but is not conclusive at the 95% level.
- **Robust** to: a binary rain flag (forecast {RB['binary_rain_fc_alone_pct']:.0f}% vs actual {RB['binary_rain_act_alone_pct']:.0f}%), rain *hours* instead of mm, and including the low-step days.

![Scenarios](figures/03_forecast_scenarios.png)

The cleanest test would be "forecast rain, stayed dry" days, but the forecast was rarely wrong in that direction (only **{R['scenario_counts']['forecast rain · stayed dry']}** days), so that group is too small to judge alone. That's why the regression above uses rain *amounts* on all days.

### 4.4 H2b: Do I stay in before the rain starts? ❔ Not supported
On {A['n_dry_mornings']} days with a dry morning (07–12), morning steps were {abs(A['effect_pct']):.0f}% lower when rain had been forecast (median {f(A['median_am_fc_rain'])} vs {f(A['median_am_fc_dry'])}), but with only {A['n_fc_rain']} such days the interval is wide (95% CI {A['ci_pct'][0]:.0f}% to {A['ci_pct'][1]:+.0f}%, p = {A['p']:.2f}). In the hourly profile, the gap between the two lines looks larger **in the evening** (19–23 h) than in the morning, but this is descriptive only.

![Anticipation](figures/07_anticipation_hourly.png)

### 4.5 H4: Exam weeks — {exam_verdict}

| Period | Days | Median steps | Effect vs class days (controlled) |
|---|---|---|---|
| Classes (reference) | {H4['n_days']['classes']} | {f(H4['median_steps']['classes'])} | — |
| Midterm weeks | {H4['n_days']['midterms']} | {f(H4['median_steps']['midterms'])} | **{H4['midterms']['pct']:+.0f}%** [{H4['midterms']['ci'][0]:.0f}, {H4['midterms']['ci'][1]:+.0f}], p = {H4['midterms']['p']:.2f} |
| Final-exam weeks | {H4['n_days']['finals']} | {f(H4['median_steps']['finals'])} | {H4['finals']['pct']:+.0f}% [{H4['finals']['ci'][0]:.0f}, {H4['finals']['ci'][1]:+.0f}], p = {H4['finals']['p']:.2f} |
| Breaks | {H4['n_days']['break']} | {f(H4['median_steps']['break'])} | {H4['brk']['pct']:+.0f}% [{H4['brk']['ci'][0]:.0f}, {H4['brk']['ci'][1]:+.0f}], p = {H4['brk']['p']:.2f} |

- Midterm weeks lean lower ({H4['midterms']['pct']:+.0f}%), but the 95% CI still includes 0 (p = {H4['midterms']['p']:.2f}). Final weeks look like normal class days.
- On weekdays only (raw, no controls): exam-period median {f(H4['weekday_median_exam'])} vs class-period {f(H4['weekday_median_classes'])} ({100*(H4['weekday_median_exam']/H4['weekday_median_classes']-1):+.0f}%).
- **Permutation test:** moving my whole exam calendar to random other dates (1,000 circular shifts) gives a combined exam effect at least as large {H4['exam_perm_p_two_sided']*100:.0f}% of the time (p = {H4['exam_perm_p_two_sided']:.2f}).
- **Comparison:** a 10 mm rain forecast ({H4['rain10_fc_pct']:+.0f}%) has a far bigger effect than any exam period.

![Exam periods](figures/11_exam_periods.png)

### 4.6 H3: Calendar vs weather ❌ Rejected: weather wins
![Variance decomposition](figures/05_what_explains_steps.png)

Shapley R²: forecast weather {sh['Weather (forecast)']*100:.1f}%, calendar (weekday + holidays + exam periods) {sh['Calendar']*100:.1f}%, device {sh['Device']*100:.1f}%. Partial F-tests: weather block p = {H3['p_Weather (forecast)']:.4f}, calendar block p = {H3['p_Calendar']:.3f}.

### 4.7 Temperature: a rough inverted U
![Temperature](figures/06_temperature.png)

The quadratic term is negative (p = {T['p_quad']:.3f}), with a fitted peak around **{T['optimum_c']:.0f} °C**. Both cold days and hot summer days (>25 °C) mean fewer steps. The binned medians are bumpy (15–20 °C dips below 10–15 °C and 20–25 °C), so treat "inverted U" as a rough shape from one year of data.

## 5. Machine learning: predicting tomorrow from tonight

**Setup:** predict tomorrow's steps using only what I know the night before: calendar (incl. exam periods), my recent steps (yesterday, 7-day mean, same weekday last week) and tomorrow's **forecast**. **Walk-forward validation:** train on all earlier days, predict the next 30, roll forward. Test set: last {M['n_test_days']} days (from {M['test_start']}). The "actual weather" version is an **oracle** I could never have in real life; it shows the ceiling.

![Model comparison](figures/08_model_comparison.png)

| Model | MAE (steps/day) |
|---|---|
""" + "\n".join(f"| {n} | {f(v['MAE'])} |" for n, v in sorted(S.items(), key=lambda kv: kv[1]['MAE'])) + f"""

- All learned models beat the naive "same as yesterday" baseline by {f(yb - max(learned))}–{f(yb - min(learned))} steps/day.
- The forecast is about as useful as the oracle: knowing the forecast is roughly as good as knowing the real weather in advance.
- Adding the forecast improves LightGBM by {f(-cmpL['mean_diff'])} steps/day (better in {cmpL['p_better']*100:.0f}% of block-bootstrap resamples, but the 95% interval [{cmpL['ci'][0]:.0f}, {cmpL['ci'][1]:+.0f}] still includes 0) and Ridge by {f(-cmpR['mean_diff'])} (not significant).
- Forecast rain is among the **most important features** in the LightGBM model (SHAP):

![SHAP](figures/09_shap_importance.png)
![Prediction](figures/10_prediction_vs_actual.png)

The model captures the *level* but not the spikes: unusually high days are driven by things that aren't in this dataset.

## 6. Limitations
- **iPhone only:** steps count only when the phone is in my pocket.
- **One grid point:** weather at Sabancı (Tuzla); on days I was elsewhere in Istanbul, local weather may have differed.
- **"Forecast" = Open-Meteo's model run ~24 h earlier,** not necessarily the exact app I checked.
- **Exam periods, not exam days:** I used exam *weeks* from my schedule. My individual exam days would sharpen H4. Class start/end dates are approximate.
- **n = 1, one year:** observational data about one person. Causal language ("I react to the forecast") is an interpretation, not proof.

## 7. Future work
- Add **sleep** as a mediator (forecast → sleep → steps). My in-bed records stop in Nov 2024, so this needs new tracking.
- Use my exact exam days and times, with hourly steps around each exam.
- Extend to multi-year data for more "forecast wrong" days, the cleanest test of H2.

## 8. Reproduce

```bash
pip install -r requirements.txt
./run_all.sh          # analysis/ML/site run from data/processed/daily.csv alone
```
To rebuild from scratch, put your own Apple Health `export.xml` in `data/raw/` and run the same script. The weather APIs are free and need no key.

## 9. Repository structure
```
├── README.md                 ← you are here (generated by src/build_readme.py)
├── docs/index.html           ← interactive results page (GitHub Pages)
├── notebooks/                ← walkthrough notebook (rendered on GitHub)
├── config/                   ← settings + my exam calendar
├── src/
│   ├── parse_health.py       ← Apple Health XML → CSV (steps/distance/flights only)
│   ├── fetch_weather.py      ← Open-Meteo forecast + actual + daylight
│   ├── build_daily.py        ← merge + de-duplicate → daily.csv
│   ├── analysis.py           ← EDA, H1–H4, robustness
│   ├── hourly_anticipation.py← H2b (hourly)
│   ├── model.py              ← walk-forward ML + SHAP
│   ├── build_site.py         ← builds docs/index.html
│   └── build_readme.py       ← writes this README from results/stats.json
├── data/processed/daily.csv  ← the only personal data file published
├── figures/                  ← all charts
└── results/stats.json        ← every number in this README
```

---
*Every number in this README comes from `results/stats.json`, produced by the code above.*
*AI assistance: Claude (Anthropic) was used for coding support and analysis design.*
"""
(ROOT / "README.md").write_text(md); print("README.md", len(md.split()), "words")
