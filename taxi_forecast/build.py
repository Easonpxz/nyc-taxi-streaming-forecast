"""Run the whole pipeline once and cache its output.

Usage: python -m taxi_forecast.build

1. load and clean the March-May 2025 trips (cached in data/trips_clean.npz)
2. replay them in pickup order through ZoneWindowCounter, snapshotting each hour
3. check the replayed table against a direct count (the SPEC falsification line)
4. save the hourly table to data/hourly_counts.npz and report forecast accuracy
"""
import sys
import time

import numpy as np

from .data import DATA_DIR, MONTHS, load_study_period, load_zones, month_bounds, to_seconds, valid_zone_ids
from .forecast import fit_and_forecast
from .pipeline import HourlyTable, direct_hourly, replay_hourly

HOURLY_FILE = DATA_DIR / "hourly_counts.npz"


def study_bounds():
    """(start, end, test_start) of the study period in seconds."""
    return (to_seconds(month_bounds(MONTHS[0])[0]), to_seconds(month_bounds(MONTHS[-1])[1]),
            to_seconds(month_bounds(MONTHS[-1])[0]))


def save_table(table, path=HOURLY_FILE):
    np.savez(path, start=table.start, zone_ids=table.zone_ids, counts=table.counts)


def load_table(path=HOURLY_FILE):
    saved = np.load(path, allow_pickle=False)
    return HourlyTable(int(saved["start"]), saved["zone_ids"], saved["counts"])


def main():
    began = time.perf_counter()
    stream, stats = load_study_period()
    for month, s in stats.items():
        print(f"{month}: {s['rows']:,} rows, kept {s['kept']:,} "
              f"(bad time {s['bad_time']:,}, bad zone {s['bad_zone']:,})")
    zone_ids = valid_zone_ids(load_zones())
    start, end, test_start = study_bounds()

    replayed = replay_hourly(stream, zone_ids, start, end)
    if not np.array_equal(replayed.counts, direct_hourly(stream, zone_ids, start, end).counts):
        sys.exit("FAILED: replayed hourly counts differ from the direct count")
    print(f"Replayed {len(stream):,} pickups into {replayed.n_hours:,} hours x "
          f"{len(zone_ids)} zones; matches the direct count.")
    save_table(replayed)

    result = fit_and_forecast(replayed, test_start)
    print("Next-hour forecast error on May 2025 (per zone-hour):")
    for name, m in result.metrics().items():
        print(f"  {name:<20} MAE {m['MAE']:6.2f}   RMSE {m['RMSE']:6.2f}")
    print(f"Saved {HOURLY_FILE.relative_to(DATA_DIR.parent)} in {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    main()
