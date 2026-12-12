"""Chronological replay: turn the trip stream into an hourly count table.

The replay feeds every pickup, in time order, into a sliding-window counter.
Each time the clock reaches an hour boundary b, it takes a snapshot of the
counter with a one-hour window. Because no pickup at or after b has been added
yet, the snapshot counts exactly the pickups in [b - 1h, b): the hour that just
ended. `direct_hourly` computes the same table in one vectorised pass and is
the reference the replay is checked against.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from .window import HOUR, ZoneWindowCounter

EPOCH = datetime(1970, 1, 1)


@dataclass
class HourlyTable:
    """Pickups per (hour, zone) for a contiguous run of whole hours.

    Invariants:
        * `start` is a multiple of 3600 (an exact clock hour).
        * `counts` has shape (n_hours, len(zone_ids)); row h covers
          [start + h*3600, start + (h+1)*3600) and column j is zone_ids[j].
        * every count is a non-negative integer; hours with no pickups are 0.
        * `zone_ids` is sorted and has no duplicates.
    """
    start: int
    zone_ids: np.ndarray
    counts: np.ndarray

    def __post_init__(self):
        if self.start % HOUR:
            raise ValueError("start must be on an hour boundary")
        if self.counts.ndim != 2 or self.counts.shape[1] != len(self.zone_ids):
            raise ValueError("counts must have one column per zone")
        if np.any(self.counts < 0):
            raise ValueError("counts must be non-negative")
        if np.any(np.diff(self.zone_ids) <= 0):
            raise ValueError("zone_ids must be sorted and unique")

    @property
    def n_hours(self):
        return self.counts.shape[0]

    def hour_starts(self):
        """Start time (seconds) of every row."""
        return self.start + HOUR * np.arange(self.n_hours, dtype=np.int64)

    def datetimes(self):
        """Start of every row as a naive datetime (NYC local time)."""
        return [EPOCH + timedelta(seconds=int(t)) for t in self.hour_starts()]

    def column(self, zone):
        """Hourly counts of one zone."""
        j = int(np.searchsorted(self.zone_ids, zone))
        if j >= len(self.zone_ids) or self.zone_ids[j] != zone:
            raise KeyError(f"zone {zone} not in table")
        return self.counts[:, j]

    def row_of(self, time):
        """Row index of the hour that contains `time` (seconds)."""
        return int((time - self.start) // HOUR)


def replay_hourly(stream, zone_ids, start, end, counter=None):
    """Replay `stream` through a window counter and snapshot it every hour.

    `start` and `end` are hour-aligned seconds; pickups outside [start, end)
    are ignored. `counter` defaults to a one-hour ZoneWindowCounter.
    """
    if start % HOUR or end % HOUR or end <= start:
        raise ValueError("start and end must be hour-aligned with start < end")
    counter = counter if counter is not None else ZoneWindowCounter(HOUR)
    if counter.window != HOUR:
        raise ValueError("hourly replay needs a one-hour window")
    zone_ids = np.asarray(sorted(zone_ids))
    column = {int(z): j for j, z in enumerate(zone_ids)}
    counts = np.zeros(((end - start) // HOUR, len(zone_ids)), dtype=np.int32)

    part = stream.between(start, end)
    add, advance, snapshot = counter.add, counter.advance, counter.counts
    row = 0
    boundary = start + HOUR
    for time, zone in zip(part.times.tolist(), part.zones.tolist()):
        while time >= boundary:            # the hour [boundary-1h, boundary) has ended
            advance(boundary)
            for z, c in snapshot().items():
                counts[row, column[z]] = c
            row += 1
            boundary += HOUR
        add(time, zone)
    while boundary <= end:                 # flush the hours after the last pickup
        advance(boundary)
        for z, c in snapshot().items():
            counts[row, column[z]] = c
        row += 1
        boundary += HOUR
    return HourlyTable(start, zone_ids, counts)


def direct_hourly(stream, zone_ids, start, end):
    """Reference table: bucket each pickup by floor(time / 1h) and count."""
    zone_ids = np.asarray(sorted(zone_ids))
    part = stream.between(start, end)
    rows = (part.times - start) // HOUR
    cols = np.searchsorted(zone_ids, part.zones)
    n_hours = (end - start) // HOUR
    flat = np.bincount(rows * len(zone_ids) + cols, minlength=n_hours * len(zone_ids))
    return HourlyTable(start, zone_ids, flat.reshape(n_hours, len(zone_ids)).astype(np.int32))
