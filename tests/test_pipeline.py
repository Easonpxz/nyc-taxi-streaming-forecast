"""Tests for the chronological replay, including the SPEC falsification line."""
from datetime import datetime

import numpy as np
import pytest

from taxi_forecast.data import DATA_DIR, MONTHS, load_study_period, load_zones, trip_file, valid_zone_ids
from taxi_forecast.pipeline import HourlyTable, direct_hourly, replay_hourly
from taxi_forecast.window import HOUR, ListScanCounter

from helpers import random_events, stream_from

START = 1_700_002_800            # an exact hour
ZONES = [1, 2, 3, 4, 5]


def synthetic_stream(seed):
    events = [(t, z) for t, z in random_events(2000, seed, max_gap=600) if t < START + 200 * HOUR]
    events = [(START + HOUR, 1), (START + HOUR, 2)] + [(t, z) for t, z in events if t >= START + HOUR]
    events.sort()
    return stream_from(events)


@pytest.mark.parametrize("seed", range(5))
def test_replay_equals_direct_count(seed):
    stream = synthetic_stream(seed)
    end = START + 200 * HOUR
    replayed = replay_hourly(stream, ZONES, START, end)
    direct = direct_hourly(stream, ZONES, START, end)
    assert np.array_equal(replayed.counts, direct.counts)
    assert replayed.counts.sum() == len(stream.between(START, end))


def test_pickup_exactly_on_boundary_counts_in_the_new_hour():
    stream = stream_from([(START + HOUR - 1, 1), (START + HOUR, 1), (START + 2 * HOUR, 1)])
    table = replay_hourly(stream, [1], START, START + 3 * HOUR)
    assert table.counts[:, 0].tolist() == [1, 1, 1]


def test_hours_without_pickups_are_zero_rows():
    stream = stream_from([(START + 10, 2), (START + 5 * HOUR + 10, 2)])
    table = replay_hourly(stream, [1, 2], START, START + 6 * HOUR)
    assert table.counts[:, 1].tolist() == [1, 0, 0, 0, 0, 1]
    assert table.counts[:, 0].tolist() == [0] * 6


def test_list_scan_counter_gives_the_same_table():
    stream = synthetic_stream(seed=9)
    end = START + 200 * HOUR
    a = replay_hourly(stream, ZONES, START, end)
    b = replay_hourly(stream, ZONES, START, end, counter=ListScanCounter(HOUR))
    assert np.array_equal(a.counts, b.counts)


def test_hourly_table_rejects_bad_shapes():
    with pytest.raises(ValueError):
        HourlyTable(START + 1, np.array([1]), np.zeros((2, 1), dtype=int))
    with pytest.raises(ValueError):
        HourlyTable(START, np.array([1]), -np.ones((2, 1), dtype=int))


have_data = all(trip_file(m).exists() for m in MONTHS) or (DATA_DIR / "trips_clean.npz").exists()


@pytest.mark.skipif(not have_data, reason="trip data not downloaded (python -m taxi_forecast.fetch)")
def test_falsification_line_on_real_data():
    """SPEC: replayed hourly counts equal a direct count for every zone and hour."""
    stream, _ = load_study_period()
    zone_ids = valid_zone_ids(load_zones())
    start = int((datetime(2025, 3, 1) - datetime(1970, 1, 1)).total_seconds())
    end = int((datetime(2025, 6, 1) - datetime(1970, 1, 1)).total_seconds())
    replayed = replay_hourly(stream, zone_ids, start, end)
    assert np.array_equal(replayed.counts, direct_hourly(stream, zone_ids, start, end).counts)
    assert replayed.counts.sum() == len(stream)
