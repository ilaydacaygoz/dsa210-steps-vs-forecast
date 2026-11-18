"""Inject the processed data + results into docs/template.html → docs/index.html (GitHub Pages)."""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
d = pd.read_csv(ROOT / "data/processed/daily.csv", parse_dates=["date"])
R = json.load(open(ROOT / "results/stats.json"))
days = [dict(d=r.date.strftime("%Y-%m-%d"), s=int(r.steps), ra=round(r.act_precip_day_mm, 1), rf=round(r.fc_precip_day_mm, 1),
             t=round(r.act_temp_mean, 1), w=r.date.strftime("%a")) for r in d.itertuples()]
html = (ROOT / "docs/template.html").read_text().replace("__DATA__", json.dumps(dict(days=days, R=R), ensure_ascii=False).replace("</", "<\\/"))
(ROOT / "docs/index.html").write_text(html); print("docs/index.html", len(html) // 1024, "KB")
