# ☔ Do I walk by the forecast — or by the weather?

**DSA 210 Course Project · İlayda Çaygöz · Sabancı University · Fall 2026**

One year of my own iPhone step counts (Nov 2025 – Nov 2026), matched day by day with **the rain forecast issued the day before**, **the rain that actually fell** at Sabancı University, and **my own exam calendar**.

> **▶ Interactive results page:** **https://ilaydacaygoz.github.io/dsa210-steps-vs-forecast/**

---

## TL;DR

| | Finding |
|---|---|
| 🌧️ **Rain matters** | On rainy days (≥1 mm) I walk **26% less** (95% CI 12–38%, p = 0.001), after controlling for weekday, holidays, exam periods and temperature. |
| 🔮 **The forecast seems to matter more than the rain** | With both in one model, *forecast* rain keeps its effect (-45% on a 10 mm day, p = 0.015) while *actual* rain drops to **-5%** (p = 0.81). This points to me planning my day around what the app says, but the two effects are not significantly different from each other (see 4.3). |
| 📚 **Exams matter less than rain** | Midterm weeks: -7% (p = 0.46), final weeks: +3% (p = 0.87). A 10 mm rain forecast (-47%) has a far bigger effect than an exam week. |
| 📅 **Weather > calendar** | Forecast weather explains more of my day-to-day variation (6.8% Shapley R²) than weekday + holidays + exam periods (4.8%). Together: only 12%. Most of what drives my steps isn't in this data. |
| 🤖 **Prediction is hard** | Tonight's forecast lowers LightGBM's error for tomorrow by 222 steps/day, but the best model is still off by ~2,856 steps/day. |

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
- I switched to a new iPhone on 21 Feb 2026. Overlapping records on the handover days are **de-duplicated** (overlapping intervals are clipped proportionally), and a `new_phone` indicator controls for any device effect (estimated -11%, p = 0.40: no significant shift).
- Day-ahead rain forecast was right (rain / no rain) on **87%** of days.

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

Median **5,136** steps/day. Midweek is my most active time (Wednesday median 5,915); Monday is the quietest (4,626).

![Weekday](figures/02_weekday.png)

### 4.2 H1: Rain reduces my steps ✅
Rainy-day median 4,780 vs dry-day median 5,370 (Mann-Whitney p = 0.005). With controls: **-26%** (95% CI -38% to -12%).

### 4.3 H2: The forecast beats reality ✅ (with a caveat)

| Model (all with controls) | R² | AIC | Rain effect on a 10 mm day |
|---|---|---|---|
| controls only | 0.060 | — | — |
| + **forecast** rain | **0.117** | **873.4** | **-47%** [-59, -32] |
| + actual rain | 0.101 | 879.8 | -39% [-52, -22] |
| + both | 0.117 | — | forecast **-45%** (p = 0.015) · actual **-5%** (p = 0.81) |

- The forecast model fits better (ΔAIC = 6.4 in its favour).
- Once the forecast is known, actual rain adds almost nothing (R² 0.117 → 0.117).
- Block bootstrap (2,000 resamples): forecast coefficient CI [-0.47, -0.03]; actual-rain CI [-0.20, 0.18].
- Permutation test (forecast shuffled within month, 1,000×): p < 0.001.
- **Caveat:** forecast and actual rain are correlated (r = 0.83). The *difference* between the two coefficients has a bootstrap CI of [-0.63, 0.15], which crosses 0 (forecast more negative in 87% of resamples). The evidence points one way but is not conclusive at the 95% level.
- **Robust** to: a binary rain flag (forecast -30% vs actual -26%), rain *hours* instead of mm, and including the low-step days.

![Scenarios](figures/03_forecast_scenarios.png)

The cleanest test would be "forecast rain, stayed dry" days, but the forecast was rarely wrong in that direction (only **6** days), so that group is too small to judge alone. That's why the regression above uses rain *amounts* on all days.

### 4.4 H2b: Do I stay in before the rain starts? ❔ Not supported
On 237 days with a dry morning (07–12), morning steps were 28% lower when rain had been forecast (median 277 vs 605), but with only 16 such days the interval is wide (95% CI -66% to +54%, p = 0.40). In the hourly profile, the gap between the two lines looks larger **in the evening** (19–23 h) than in the morning, but this is descriptive only.

![Anticipation](figures/07_anticipation_hourly.png)

### 4.5 H4: Exam weeks — ❌ Not supported

| Period | Days | Median steps | Effect vs class days (controlled) |
|---|---|---|---|
| Classes (reference) | 166 | 5,413 | — |
| Midterm weeks | 42 | 4,754 | **-7%** [-25, +14], p = 0.46 |
| Final-exam weeks | 21 | 4,928 | +3% [-29, +50], p = 0.87 |
| Breaks | 133 | 5,184 | +9% [-13, +37], p = 0.45 |

- Midterm weeks lean lower (-7%), but the 95% CI still includes 0 (p = 0.46). Final weeks look like normal class days.
- On weekdays only (raw, no controls): exam-period median 5,022 vs class-period 5,435 (-8%).
- **Permutation test:** moving my whole exam calendar to random other dates (1,000 circular shifts) gives a combined exam effect at least as large 77% of the time (p = 0.77).
- **Comparison:** a 10 mm rain forecast (-47%) has a far bigger effect than any exam period.

![Exam periods](figures/11_exam_periods.png)

### 4.6 H3: Calendar vs weather ❌ Rejected: weather wins
![Variance decomposition](figures/05_what_explains_steps.png)

Shapley R²: forecast weather 6.8%, calendar (weekday + holidays + exam periods) 4.8%, device 0.4%. Partial F-tests: weather block p = 0.0001, calendar block p = 0.074.

### 4.7 Temperature: a rough inverted U
![Temperature](figures/06_temperature.png)

The quadratic term is negative (p = 0.028), with a fitted peak around **13 °C**. Both cold days and hot summer days (>25 °C) mean fewer steps. The binned medians are bumpy (15–20 °C dips below 10–15 °C and 20–25 °C), so treat "inverted U" as a rough shape from one year of data.

## 5. Machine learning: predicting tomorrow from tonight

**Setup:** predict tomorrow's steps using only what I know the night before: calendar (incl. exam periods), my recent steps (yesterday, 7-day mean, same weekday last week) and tomorrow's **forecast**. **Walk-forward validation:** train on all earlier days, predict the next 30, roll forward. Test set: last 185 days (from 2026-05-17). The "actual weather" version is an **oracle** I could never have in real life; it shows the ceiling.

![Model comparison](figures/08_model_comparison.png)

| Model | MAE (steps/day) |
|---|---|
| Ridge · Actual weather (oracle) | 2,856 |
| Ridge · Forecast weather | 2,857 |
| Ridge · No weather | 2,867 |
| Baseline: last-7-day mean | 2,976 |
| LightGBM · Forecast weather | 3,006 |
| LightGBM · Actual weather (oracle) | 3,124 |
| LightGBM · No weather | 3,228 |
| Baseline: same weekday last week | 3,907 |
| Baseline: yesterday | 4,009 |

- All learned models beat the naive "same as yesterday" baseline by 782–1,153 steps/day.
- The forecast is about as useful as the oracle: knowing the forecast is roughly as good as knowing the real weather in advance.
- Adding the forecast improves LightGBM by 222 steps/day (better in 96% of block-bootstrap resamples, but the 95% interval [-462, +31] still includes 0) and Ridge by 11 (not significant).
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
