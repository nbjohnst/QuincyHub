import csv
import json
from datetime import datetime, timezone

INPUT_CSV = "pallet_log.csv"
OUTPUT_JSON = "pallet_log.json"

def csv_to_json():
    units = []
    with open(INPUT_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            units.append({
                "unit_id": int(row["ID"]),
                "time_on_line_s": float(row["Time_on_Line(s)"]),
                "stuck": str(row["Stuck"]).strip().lower() == "true"
            })

    payload = {
        "source": "blob-unitizer-line-v0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "units": units
    }

    with open(OUTPUT_JSON, "w") as out:
        json.dump(payload, out, indent=2)

    print(f"Wrote {len(units)} units to {OUTPUT_JSON}")

if __name__ == "__main__":
    csv_to_json()

