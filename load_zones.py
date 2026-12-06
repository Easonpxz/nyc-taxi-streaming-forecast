"""Load the official TLC zone CSV and build an index keyed by LocationID."""
import argparse
import csv
from collections import Counter
from pathlib import Path


def load_zones(path):
    zones = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"LocationID", "Borough", "Zone", "service_zone"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required TLC zone columns")
        for row in reader:
            zone_id = int(row["LocationID"])
            if zone_id in zones:
                raise ValueError(f"Duplicate LocationID: {zone_id}")
            zones[zone_id] = row
    if not zones:
        raise ValueError("CSV contains no zone records")
    return zones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path,
                        default=Path(__file__).parent / "data/taxi_zone_lookup.csv")
    args = parser.parse_args()
    zones = load_zones(args.csv)
    print(f"Loaded {len(zones)} taxi zone records.")
    print(f"Hash-map index: {len(zones)} unique LocationID keys.")
    for borough, count in sorted(Counter(z["Borough"] for z in zones.values()).items()):
        print(f"  {borough}: {count}")
    print("Scope: zone metadata only; trip replay and forecasting are not implemented yet.")


if __name__ == "__main__":
    main()
