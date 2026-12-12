"""Clean the March-May 2025 trip files and summarise what was kept.

Usage: python load_trips.py   (reads the parquet files, not the cache)
"""
from taxi_forecast.build import study_bounds
from taxi_forecast.data import UNKNOWN_ZONES, load_study_period, load_zones, valid_zone_ids
from taxi_forecast.pipeline import direct_hourly


def main():
    zones = load_zones()
    print(f"Zone lookup: {len(zones)} LocationIDs ({len(UNKNOWN_ZONES)} unknown/N/A excluded)")
    stream, stats = load_study_period(use_cache=False)
    print(f"{'month':<8}{'rows':>12}{'bad time':>11}{'bad zone':>11}{'kept':>12}")
    for month, s in stats.items():
        print(f"{month:<8}{s['rows']:>12,}{s['bad_time']:>11,}{s['bad_zone']:>11,}{s['kept']:>12,}")
    print("bad time = missing or outside the file's month; bad zone = 264/265 or not in lookup")

    start, end, test_start = study_bounds()
    table = direct_hourly(stream, valid_zone_ids(zones), start, end)
    observed = table.counts.sum(axis=0) > 0
    cells = table.counts[:, observed]
    test = stream.between(test_start, end)
    print(f"Kept {len(stream):,} pickups; {observed.sum()} zones have at least one; "
          f"{(cells == 0).mean():.1%} of their zone-hours have zero")
    print(f"Chronological split: train Mar-Apr {len(stream) - len(test):,} trips; test May {len(test):,} trips")


if __name__ == "__main__":
    main()
