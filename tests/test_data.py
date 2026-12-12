"""Tests for loading and cleaning the TLC files."""
from datetime import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from taxi_forecast.data import TripStream, clean_month, load_zones, table_to_stream, valid_zone_ids


def test_real_zone_table_has_265_unique_ids():
    zones = load_zones()
    assert len(zones) == 265
    assert 264 not in valid_zone_ids(zones) and 265 not in valid_zone_ids(zones)


def test_zone_table_rejects_duplicates_and_missing_columns(tmp_path):
    dup = tmp_path / "dup.csv"
    dup.write_text("LocationID,Borough,Zone,service_zone\n1,EWR,Newark,EWR\n1,EWR,Newark,EWR\n")
    with pytest.raises(ValueError):
        load_zones(dup)
    bad = tmp_path / "bad.csv"
    bad.write_text("LocationID,Borough\n1,EWR\n")
    with pytest.raises(ValueError):
        load_zones(bad)


def test_clean_month_drops_bad_times_and_zones(tmp_path):
    times = [datetime(2025, 3, 1, 0, 5), datetime(2025, 3, 31, 23, 59), datetime(2025, 4, 1, 0, 0),
             datetime(2008, 12, 31, 23, 0), None, datetime(2025, 3, 2), datetime(2025, 3, 3)]
    zones = [1, 132, 1, 1, 1, 264, 999]
    path = tmp_path / "trips.parquet"
    pq.write_table(pa.table({"tpep_pickup_datetime": pa.array(times, type=pa.timestamp("us")),
                             "PULocationID": pa.array(zones, type=pa.int32()),
                             "fare_amount": pa.array([1.0] * 7)}), path)
    kept, stats = clean_month(path, "2025-03", valid_zone_ids(load_zones()))
    assert stats == {"rows": 7, "bad_time": 3, "bad_zone": 2, "kept": 2}
    assert kept["PULocationID"].to_pylist() == [1, 132]
    stream = table_to_stream(kept)
    assert stream.times[1] - stream.times[0] == (datetime(2025, 3, 31, 23, 59) - datetime(2025, 3, 1, 0, 5)).total_seconds()


def test_trip_stream_must_be_sorted_and_slices_by_time():
    with pytest.raises(ValueError):
        TripStream(np.array([5, 3]), np.array([1, 1]))
    stream = TripStream(np.array([1, 2, 2, 5, 9]), np.array([1, 1, 2, 3, 4]))
    part = stream.between(2, 9)
    assert part.times.tolist() == [2, 2, 5] and part.zones.tolist() == [1, 2, 3]
