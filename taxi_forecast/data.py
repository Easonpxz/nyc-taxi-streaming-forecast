"""Load the TLC taxi zone lookup table and the Yellow Taxi trip files.

Trips are reduced to two fields, pickup time and pickup zone, cleaned, and
returned as a time-sorted stream (two parallel NumPy arrays). Pickup times are
naive New York local times stored as integer seconds since 1970-01-01.
"""
import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ZONE_FILE = "taxi_zone_lookup.csv"
MONTHS = ["2025-03", "2025-04", "2025-05"]
TRAIN_MONTHS = ["2025-03", "2025-04"]   # May is the chronological holdout
TRIP_COLUMNS = ["tpep_pickup_datetime", "PULocationID"]
UNKNOWN_ZONES = {264, 265}              # "Unknown" and "N/A" rows of the lookup
ZONE_COLUMNS = {"LocationID", "Borough", "Zone", "service_zone"}


def trip_file(month, data_dir=DATA_DIR):
    """Path of the Yellow Taxi parquet file for a month such as '2025-03'."""
    return Path(data_dir) / f"yellow_tripdata_{month}.parquet"


def load_zones(path=DATA_DIR / ZONE_FILE):
    """Read the zone lookup CSV into a dict keyed by integer LocationID.

    Raises ValueError if a required column is missing, an ID repeats, or the
    file has no rows.
    """
    zones = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not ZONE_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError("CSV is missing required TLC zone columns")
        for row in reader:
            zone_id = int(row["LocationID"])
            if zone_id in zones:
                raise ValueError(f"Duplicate LocationID: {zone_id}")
            zones[zone_id] = row
    if not zones:
        raise ValueError("CSV contains no zone records")
    return zones


def valid_zone_ids(zones):
    """Zone IDs a trip may be assigned to: in the lookup and not Unknown/N/A."""
    return sorted(set(zones) - UNKNOWN_ZONES)


def month_bounds(month):
    """(start, end) datetimes of a month string; end is exclusive."""
    start = datetime.strptime(month, "%Y-%m")
    end = start.replace(year=start.year + start.month // 12, month=start.month % 12 + 1)
    return start, end


def to_seconds(dt):
    """Naive datetime -> integer seconds since 1970-01-01 (no time zone shift)."""
    return int((dt - datetime(1970, 1, 1)).total_seconds())


def clean_month(path, month, zone_ids):
    """Read one monthly file and keep only usable trips.

    A trip is kept when its pickup time is present and inside `month`, and its
    pickup zone is in `zone_ids`. Returns (kept_table, stats) where stats counts
    rows, bad_time (missing or outside the month), bad_zone, and kept.
    """
    table = pq.read_table(path, columns=TRIP_COLUMNS)
    ts = table["tpep_pickup_datetime"]
    zone = table["PULocationID"]
    start, end = month_bounds(month)
    lo, hi = pa.scalar(start, type=ts.type), pa.scalar(end, type=ts.type)

    missing = pc.fill_null(pc.or_(pc.is_null(ts), pc.is_null(zone)), True)
    in_month = pc.fill_null(pc.and_(pc.greater_equal(ts, lo), pc.less(ts, hi)), False)
    known = pc.fill_null(pc.is_in(zone, value_set=pa.array(sorted(zone_ids), type=zone.type)), False)

    valid_time = pc.and_(pc.invert(missing), in_month)
    keep = pc.and_(valid_time, known)
    kept = table.filter(keep)
    stats = {
        "rows": table.num_rows,
        "bad_time": pc.sum(pc.cast(pc.invert(valid_time), pa.int64())).as_py() or 0,
        "bad_zone": pc.sum(pc.cast(pc.and_(valid_time, pc.invert(known)), pa.int64())).as_py() or 0,
        "kept": kept.num_rows,
    }
    return kept, stats


@dataclass
class TripStream:
    """A time-ordered stream of pickups.

    Invariants:
        * `times` and `zones` have the same length; element i is one trip.
        * `times` is non-decreasing (trips are in pickup order).
        * every value of `zones` is a valid zone ID (not 264/265, in the lookup).
    """
    times: np.ndarray   # int64 seconds since 1970-01-01, naive NYC local time
    zones: np.ndarray   # int16 pickup LocationID

    def __post_init__(self):
        if len(self.times) != len(self.zones):
            raise ValueError("times and zones must have the same length")
        if len(self.times) > 1 and np.any(np.diff(self.times) < 0):
            raise ValueError("times must be sorted in pickup order")

    def __len__(self):
        return len(self.times)

    def between(self, start, end):
        """Sub-stream of trips with start <= time < end (seconds), via binary search."""
        i, j = np.searchsorted(self.times, [start, end], side="left")
        return TripStream(self.times[i:j], self.zones[i:j])


def table_to_stream(table):
    """Convert a cleaned arrow table to a sorted TripStream."""
    micros = table["tpep_pickup_datetime"].cast(pa.timestamp("us")).cast(pa.int64())
    times = micros.to_numpy() // 1_000_000
    zones = table["PULocationID"].to_numpy().astype(np.int16)
    order = np.argsort(times, kind="stable")
    return TripStream(times[order].astype(np.int64), zones[order])


def load_study_period(data_dir=DATA_DIR, months=MONTHS, use_cache=True):
    """Load, clean and sort all study-period trips.

    Returns (stream, stats_by_month). The sorted stream is cached in
    data/trips_clean.npz so later runs (tests, the app) skip the parquet files.
    """
    data_dir = Path(data_dir)
    cache = data_dir / "trips_clean.npz"
    if use_cache and cache.exists():
        saved = np.load(cache, allow_pickle=False)
        stats = {m: dict(zip(["rows", "bad_time", "bad_zone", "kept"], saved[f"stats_{m}"].tolist()))
                 for m in months}
        return TripStream(saved["times"], saved["zones"]), stats

    zone_ids = valid_zone_ids(load_zones(data_dir / ZONE_FILE))
    tables, stats = [], {}
    for month in months:
        path = trip_file(month, data_dir)
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run: python -m taxi_forecast.fetch")
        kept, stats[month] = clean_month(path, month, zone_ids)
        tables.append(kept)
    stream = table_to_stream(pa.concat_tables(tables))
    if use_cache:
        np.savez(cache, times=stream.times, zones=stream.zones,
                 **{f"stats_{m}": np.array([stats[m][k] for k in ("rows", "bad_time", "bad_zone", "kept")])
                    for m in months})
    return stream, stats
