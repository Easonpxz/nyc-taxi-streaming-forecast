"""Validate NYC TLC Yellow Taxi trip files for the study period (March-May 2025).

Reads only the two columns the pipeline needs, drops records that cannot be
assigned to a valid pickup hour and taxi zone, and reports what remains.
"""
import argparse
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from load_zones import load_zones

ROOT = Path(__file__).resolve().parent
MONTHS = ["2025-03", "2025-04", "2025-05"]
TRAIN_MONTHS = {"2025-03", "2025-04"}  # May is the chronological holdout
COLUMNS = ["tpep_pickup_datetime", "PULocationID"]
UNKNOWN_ZONES = {264, 265}  # "Unknown" and "N/A" rows in the zone lookup


def month_bounds(month):
    start = datetime.strptime(month, "%Y-%m")
    end = start.replace(year=start.year + start.month // 12, month=start.month % 12 + 1)
    return start, end


def clean_month(path, month, zone_ids):
    """Return (kept_table, stats) for one monthly file."""
    table = pq.read_table(path, columns=COLUMNS)
    ts = table["tpep_pickup_datetime"]
    zone = table["PULocationID"]
    start, end = month_bounds(month)
    lo, hi = pa.scalar(start, type=ts.type), pa.scalar(end, type=ts.type)

    missing = pc.or_(pc.is_null(ts), pc.is_null(zone))
    in_month = pc.and_(pc.greater_equal(ts, lo), pc.less(ts, hi))
    known = pc.is_in(zone, value_set=pa.array(sorted(zone_ids - UNKNOWN_ZONES), type=zone.type))

    missing = pc.fill_null(missing, True)
    in_month = pc.fill_null(in_month, False)
    known = pc.fill_null(known, False)

    valid_time = pc.and_(pc.invert(missing), in_month)
    keep = pc.and_(valid_time, known)
    bad_time = pc.invert(valid_time)
    bad_zone = pc.and_(valid_time, pc.invert(known))
    stats = {
        "rows": table.num_rows,
        "bad_time": pc.sum(pc.cast(bad_time, pa.int64())).as_py() or 0,
        "bad_zone": pc.sum(pc.cast(bad_zone, pa.int64())).as_py() or 0,
    }
    kept = table.filter(keep)
    stats["kept"] = kept.num_rows
    return kept, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    zones = load_zones(args.data / "taxi_zone_lookup.csv")
    print(f"Zone lookup: {len(zones)} LocationIDs ({len(UNKNOWN_ZONES)} unknown/N/A excluded)")

    kept_tables, train_trips, test_trips = [], 0, 0
    print(f"{'month':<8}{'rows':>12}{'bad time':>11}{'bad zone':>11}{'kept':>12}")
    for month in MONTHS:
        path = args.data / f"yellow_tripdata_{month}.parquet"
        if not path.exists():
            raise SystemExit(f"Missing {path}; run ./download_trips.sh first")
        kept, s = clean_month(path, month, set(zones))
        kept_tables.append(kept)
        if month in TRAIN_MONTHS:
            train_trips += s["kept"]
        else:
            test_trips += s["kept"]
        print(f"{month:<8}{s['rows']:>12,}{s['bad_time']:>11,}{s['bad_zone']:>11,}{s['kept']:>12,}")
    print("bad time = missing or outside the file's month; "
          "bad zone = 264/265 or not in lookup")

    trips = pa.concat_tables(kept_tables)
    ts = trips["tpep_pickup_datetime"]
    hours = pc.floor_temporal(ts, unit="hour")
    zone_hours = pa.table({"zone": trips["PULocationID"], "hour": hours}).group_by(["zone", "hour"]).aggregate([])
    first, last = pc.min(ts).as_py(), pc.max(ts).as_py()
    print(f"Kept {trips.num_rows:,} trips from {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M}")
    n_zones = len(pc.unique(trips["PULocationID"]))
    period_hours = int((month_bounds(MONTHS[-1])[1] - month_bounds(MONTHS[0])[0]).total_seconds() // 3600)
    possible = n_zones * period_hours
    print(f"Pickup zones observed: {n_zones:,}; zone-hours with pickups: {zone_hours.num_rows:,} "
          f"of {possible:,} ({1 - zone_hours.num_rows / possible:.1%} have zero)")
    print(f"Chronological split: train Mar-Apr {train_trips:,} trips; test May {test_trips:,} trips")


if __name__ == "__main__":
    main()
