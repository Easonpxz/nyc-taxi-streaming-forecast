"""Tests for the sliding-window counters (the DS&A decision)."""
import pytest

from taxi_forecast.window import HOUR, ListScanCounter, ZoneWindowCounter

from helpers import check_counter, random_events

COUNTERS = [ZoneWindowCounter, ListScanCounter]


@pytest.mark.parametrize("counter_cls", COUNTERS)
@pytest.mark.parametrize("seed", range(5))
def test_matches_brute_force_on_random_streams(counter_cls, seed):
    check_counter(counter_cls, random_events(400, seed), HOUR)


@pytest.mark.parametrize("counter_cls", COUNTERS)
def test_window_includes_lower_edge_and_excludes_older(counter_cls):
    counter = counter_cls(10)
    counter.add(100, 7)
    counter.advance(110)            # 100 == now - window: still inside
    assert counter.count(7) == 1
    counter.advance(111)            # now outside
    assert counter.count(7) == 0
    assert counter.counts() == {}


@pytest.mark.parametrize("counter_cls", COUNTERS)
def test_idle_zone_expires_when_other_zones_keep_arriving(counter_cls):
    counter = counter_cls(HOUR)
    counter.add(0, 1)
    for t in range(4000, 4100):     # zone 2 is busy, zone 1 has no new pickups
        counter.add(t, 2)
    assert counter.count(1) == 0
    assert counter.counts() == {2: 100}


class StaleDequeCounter(ZoneWindowCounter):
    """Plausible bug: expire old times only when a zone receives a new pickup."""

    def count(self, zone):
        queue = self._events.get(zone)
        return len(queue) if queue else 0

    def counts(self):
        return {zone: len(queue) for zone, queue in self._events.items()}


def test_oracle_check_catches_counter_that_forgets_idle_zones():
    # The broken version passes a stream where every zone stays busy ...
    busy = [(t, 1 + t % 2) for t in range(0, 200)]
    check_counter(StaleDequeCounter, busy, HOUR, zones=(1, 2))
    # ... but the random streams with long pauses expose it.
    with pytest.raises(AssertionError):
        check_counter(StaleDequeCounter, random_events(400, seed=0), HOUR)


@pytest.mark.parametrize("counter_cls", COUNTERS)
def test_time_cannot_go_backwards(counter_cls):
    counter = counter_cls(HOUR)
    counter.add(50, 1)
    with pytest.raises(ValueError):
        counter.add(49, 1)
    with pytest.raises(ValueError):
        counter.advance(10)


@pytest.mark.parametrize("counter_cls", COUNTERS)
def test_window_must_be_positive(counter_cls):
    with pytest.raises(ValueError):
        counter_cls(0)


def test_deque_memory_is_bounded_by_window_but_list_keeps_everything():
    events = random_events(3000, seed=1)
    deques, scan = ZoneWindowCounter(HOUR), ListScanCounter(HOUR)
    for t, z in events:
        deques.add(t, z)
        scan.add(t, z)
    deques.counts()                 # expire every zone
    now = events[-1][0]
    in_window = sum(1 for t, _ in events if t >= now - HOUR)
    assert deques.stored() == in_window
    assert scan.stored() == len(events)
