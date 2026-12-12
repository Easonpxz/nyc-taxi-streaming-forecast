"""Compare the two window counters on the same replayed pickups.

The workload is the streaming feature itself: for each pickup, in time order,
add it to the counter and immediately read the one-hour count for its zone.
Time is measured without tracing; peak memory is measured in a second run with
tracemalloc. The two counters must return identical counts for every pickup.
"""
import time
import tracemalloc
from dataclasses import dataclass

from .window import HOUR, ListScanCounter, ZoneWindowCounter

COUNTERS = {"hash map of deques": ZoneWindowCounter, "list scan": ListScanCounter}


def stream_counts(counter, times, zones):
    """Add each pickup and record the count of its zone right after."""
    add, count = counter.add, counter.count
    out = []
    for t, z in zip(times, zones):
        add(t, z)
        out.append(count(z))
    return out


@dataclass
class BenchmarkRow:
    counter: str
    pickups: int
    seconds: float
    peak_kib: float
    stored_at_end: int


def run(stream, window=HOUR):
    """Benchmark both counters on `stream`; returns (rows, counts_match)."""
    times, zones = stream.times.tolist(), stream.zones.tolist()
    rows, outputs = [], {}
    for name, cls in COUNTERS.items():
        counter = cls(window)
        start = time.perf_counter()
        outputs[name] = stream_counts(counter, times, zones)
        seconds = time.perf_counter() - start

        tracemalloc.start()
        traced = cls(window)
        stream_counts(traced, times, zones)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(BenchmarkRow(name, len(times), seconds, peak / 1024, counter.stored()))
    first, second = outputs.values()
    return rows, first == second
