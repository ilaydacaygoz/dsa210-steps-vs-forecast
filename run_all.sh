#!/usr/bin/env bash
# Reproduce the whole project. Step 1 needs your own Apple Health export at data/raw/export.xml;
# steps 3–6 run from the committed data/processed/daily.csv alone.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f data/raw/export.xml ]; then
  python src/parse_health.py data/raw/export.xml data/interim      # 1. Apple Health XML → record CSVs
  python src/fetch_weather.py actual   2025-11-04 2026-11-17         # 2. observed weather (ERA5)
  python src/fetch_weather.py forecast 2025-11-04 2026-11-17         #    day-ahead forecast archive
  python src/build_daily.py                                          #    merge → data/processed/daily.csv
  python src/hourly_anticipation.py                                  #    hourly test (needs raw records)
fi
python src/analysis.py        # 3. EDA + hypothesis tests → figures/, results/stats.json
python src/model.py           # 4. walk-forward ML
python src/build_site.py      # 5. interactive page → docs/index.html
python src/build_readme.py    # 6. README from results/stats.json
