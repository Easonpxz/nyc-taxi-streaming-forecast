"""Sliding-window pickup counters: the project's data-structure decision.

Both classes answer the same question for a stream of pickups that arrives in
time order: how many pickups did zone z have in the window [now - W, now]?

ZoneWindowCounter (chosen)  hash map {zone: deque of pickup times}
    add       amortised O(1): append, then pop expired times from the left
    count     amortised O(1): pop expired times of that zone, return len(deque)
    counts    O(Z + expired)  for all Z zones
    memory    O(pickups inside the window)

ListScanCounter (alternative)  one list of every pickup ever added
    add       O(1): append
    count     O(K): scan backwards from the newest pickup until a time falls
              outside the window; K = pickups of *all* zones in the window
    counts    O(K)
    memory    O(N) for N pickups replayed so far (nothing is ever removed)
"""
from collections import deque

HOUR = 3600


class ZoneWindowCounter:
    """Per-zone pickup counts over the sliding window [now - window, now].

    Invariants (true whenever a public method returns):
        1. `now` never decreases; `add` and `advance` reject earlier times.
        2. every stored time is <= `now`, and each zone's deque is sorted
           ascending, because times are appended in arrival order.
        3. `count(z)` and `counts()` never include a time < now - window:
           expired times are removed from the left of a deque before it is
           counted, even for a zone that has had no new pickup for a while
           (expiry is lazy, so an idle zone may hold expired times until
           it is next read).
    """

    def __init__(self, window=HOUR):
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.now = None
        self._events = {}   # zone -> deque[int] of pickup times, ascending

    def _move_clock(self, time):
        if self.now is not None and time < self.now:
            raise ValueError(f"time {time} is earlier than the current time {self.now}")
        self.now = time

    def _evict(self, zone, queue):
        cutoff = self.now - self.window
        while queue and queue[0] < cutoff:
            queue.popleft()
        if not queue:
            del self._events[zone]

    def add(self, time, zone):
        """Record one pickup at `time` (seconds) in `zone` and move the clock to it."""
        self._move_clock(time)
        queue = self._events.get(zone)
        if queue is None:
            queue = self._events[zone] = deque()
        queue.append(time)
        self._evict(zone, queue)

    def advance(self, time):
        """Move the clock forward without a pickup (e.g. to an hour boundary)."""
        self._move_clock(time)

    def count(self, zone):
        """Pickups in `zone` with now - window <= time <= now."""
        queue = self._events.get(zone)
        if queue is None:
            return 0
        self._evict(zone, queue)
        return len(queue) if zone in self._events else 0

    def counts(self):
        """{zone: count} for every zone with at least one pickup in the window."""
        for zone, queue in list(self._events.items()):
            self._evict(zone, queue)
        return {zone: len(queue) for zone, queue in self._events.items()}

    def stored(self):
        """Number of pickup times currently held in memory."""
        return sum(len(queue) for queue in self._events.values())


class ListScanCounter:
    """The alternative: keep every pickup in one list and scan it per query.

    Invariants:
        1. `now` never decreases; `add` and `advance` reject earlier times.
        2. `_times` is sorted ascending and `_zones[i]` is the zone of
           `_times[i]`; nothing is ever removed.
        3. counts include exactly the stored pickups with
           now - window <= time <= now.
    """

    def __init__(self, window=HOUR):
        if window <= 0:
            raise ValueError("window must be positive")
        self.window = window
        self.now = None
        self._times = []
        self._zones = []

    def _move_clock(self, time):
        if self.now is not None and time < self.now:
            raise ValueError(f"time {time} is earlier than the current time {self.now}")
        self.now = time

    def add(self, time, zone):
        """Record one pickup at `time` (seconds) in `zone` and move the clock to it."""
        self._move_clock(time)
        self._times.append(time)
        self._zones.append(zone)

    def advance(self, time):
        """Move the clock forward without a pickup."""
        self._move_clock(time)

    def count(self, zone):
        """Scan newest-to-oldest, stopping at the first time outside the window."""
        if self.now is None:
            return 0
        cutoff = self.now - self.window
        times, zones = self._times, self._zones
        total = 0
        i = len(times) - 1
        while i >= 0 and times[i] >= cutoff:
            if zones[i] == zone:
                total += 1
            i -= 1
        return total

    def counts(self):
        """{zone: count} for every zone with at least one pickup in the window."""
        result = {}
        if self.now is None:
            return result
        cutoff = self.now - self.window
        i = len(self._times) - 1
        while i >= 0 and self._times[i] >= cutoff:
            zone = self._zones[i]
            result[zone] = result.get(zone, 0) + 1
            i -= 1
        return result

    def stored(self):
        """Number of pickup times currently held in memory."""
        return len(self._times)
