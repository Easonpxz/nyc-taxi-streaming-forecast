"""Shared test helpers: a brute-force oracle and random pickup streams."""
import random

import numpy as np

from taxi_forecast.data import TripStream


def oracle_count(events, now, zone, window):
    """Count pickups of `zone` with now - window <= time <= now by brute force."""
    return sum(1 for t, z in events if z == zone and now - window <= t <= now)


def random_events(n, seed, zones=(1, 2, 3, 4, 5), max_gap=900):
    """n (time, zone) pickups in time order; gaps include 0 (ties) and long pauses."""
    rng = random.Random(seed)
    t, events = 1_700_000_000, []
    for _ in range(n):
        t += rng.choice([0, 0, rng.randint(1, max_gap), rng.randint(3600, 9000)])
        events.append((t, rng.choice(zones)))
    return events


def check_counter(counter_cls, events, window, zones=(1, 2, 3, 4, 5)):
    """Feed `events` into a counter; after every pickup compare all zones to the oracle.

    Raises AssertionError on the first mismatch.
    """
    counter = counter_cls(window)
    seen = []
    for t, z in events:
        counter.add(t, z)
        seen.append((t, z))
        for zone in zones:
            assert counter.count(zone) == oracle_count(seen, t, zone, window), (t, zone)
    expected = {z: oracle_count(seen, counter.now, z, window) for z in zones}
    assert counter.counts() == {z: c for z, c in expected.items() if c}


def stream_from(events):
    times = np.array([t for t, _ in events], dtype=np.int64)
    zones = np.array([z for _, z in events], dtype=np.int16)
    return TripStream(times, zones)
