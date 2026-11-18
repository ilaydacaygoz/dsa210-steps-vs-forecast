# Central settings — edit here, everything else reads from this file.
STUDY_START, STUDY_END = "2025-11-18", "2026-11-17"   # last 12 full months of the export
LAT, LON = 40.89, 29.38            # Sabancı University (Tuzla) — weather grid point
TIMEZONE = "Europe/Istanbul"
LOW_STEP_THRESHOLD = 300           # days below this are flagged as "phone probably not carried"
RAIN_DAY_MM = 1.0                  # ≥1 mm during waking hours (08–22) = rainy day
NEW_PHONE_DATE = "2026-02-22"      # first full day on the new iPhone (device-change control)
