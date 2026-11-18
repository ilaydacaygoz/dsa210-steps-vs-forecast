"""Parse Apple Health export.xml into tidy record-level CSVs (steps, distance, flights).
Only activity types are extracted; all other (sensitive) record types are ignored."""
import sys, csv, xml.etree.ElementTree as ET
from pathlib import Path

KEEP = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierDistanceWalkingRunning": "distance",
    "HKQuantityTypeIdentifierFlightsClimbed": "flights",
}

def main(xml_path, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    files = {k: open(out_dir / f"{v}_records.csv", "w", newline="", encoding="utf-8") for k, v in KEEP.items()}
    writers = {k: csv.writer(f) for k, f in files.items()}
    for w in writers.values():
        w.writerow(["source", "start", "end", "value", "unit"])
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag == "Record":
            t = el.get("type")
            if t in KEEP:
                writers[t].writerow([el.get("sourceName", "").strip(), el.get("startDate"),
                                     el.get("endDate"), el.get("value"), el.get("unit")])
        if el.tag in ("Record", "Workout", "ActivitySummary", "Correlation"):
            el.clear()
    for f in files.values():
        f.close()

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
