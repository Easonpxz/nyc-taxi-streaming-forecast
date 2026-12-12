"""Next-hour pickup forecasts per zone, evaluated on a chronological holdout.

At the start of hour h the forecaster may use only hours before h:
    lag1     pickups in hour h-1 (the replay's snapshot at boundary h)
    lag24    pickups in hour h-24 (same hour yesterday)
    lag168   pickups in hour h-168 (same hour last week)
    profile  mean pickups for this zone, weekday and hour of day over the
             training months only
Three forecasts are compared on the test month:
    historical average   profile alone (baseline)
    last hour            lag1 alone (persistence baseline)
    linear model         per-zone least squares on [1, lag1, lag24, lag168, profile],
                         fitted on training hours, predictions clipped at 0
"""
from dataclasses import dataclass

import numpy as np

from .window import HOUR

FEATURES = ["intercept", "lag1", "lag24", "lag168", "profile"]
MAX_LAG = 168


def weekday_hour(hour_starts):
    """Weekday (Monday=0) and hour of day for hour-start times in seconds."""
    hours = hour_starts // HOUR
    days = hours // 24
    return (days + 3) % 7, hours % 24     # 1970-01-01 was a Thursday


def profile_table(table, train_rows):
    """Mean count per (weekday, hour, zone) over the given training rows.

    Returns an array of shape (7, 24, n_zones). A (weekday, hour) slot with no
    training rows falls back to the zone's overall training mean.
    """
    weekday, hour = weekday_hour(table.hour_starts())
    sums = np.zeros((7, 24, table.counts.shape[1]))
    seen = np.zeros((7, 24, 1))
    np.add.at(sums, (weekday[train_rows], hour[train_rows]), table.counts[train_rows])
    np.add.at(seen, (weekday[train_rows], hour[train_rows]), 1)
    overall = table.counts[train_rows].mean(axis=0)
    return np.where(seen > 0, sums / np.maximum(seen, 1), overall)


def feature_matrix(table, profile):
    """Features for every hour h >= MAX_LAG; shape (n_rows, n_zones, 5).

    Row r describes hour h = MAX_LAG + r and uses only counts from hours < h.
    """
    c = table.counts.astype(float)
    h = np.arange(MAX_LAG, table.n_hours)
    weekday, hour = weekday_hour(table.hour_starts()[h])
    return np.stack([
        np.ones_like(c[h]),
        c[h - 1],
        c[h - 24],
        c[h - 168],
        profile[weekday, hour],
    ], axis=2)


@dataclass
class ForecastResult:
    """Test-month forecasts.

    Invariants: `actual` and every array in `predictions` have shape
    (len(hour_starts), len(zone_ids)); `coefficients` has shape
    (len(zone_ids), len(FEATURES)); predictions are non-negative.
    """
    zone_ids: np.ndarray
    hour_starts: np.ndarray
    actual: np.ndarray
    predictions: dict
    coefficients: np.ndarray

    def metrics(self):
        """{forecast name: {"MAE": ..., "RMSE": ...}} over all test zone-hours."""
        out = {}
        for name, pred in self.predictions.items():
            err = pred - self.actual
            out[name] = {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean()))}
        return out

    def zone_mae(self, name):
        """Mean absolute error per zone for one forecast."""
        return np.abs(self.predictions[name] - self.actual).mean(axis=0)


def fit_and_forecast(table, test_start):
    """Fit on hours before `test_start` (seconds), forecast every hour from it on."""
    first_test = table.row_of(test_start)
    if not MAX_LAG < first_test < table.n_hours:
        raise ValueError("test_start must leave a training period of more than one week")
    train_rows = np.arange(first_test)
    profile = profile_table(table, train_rows)
    X = feature_matrix(table, profile)                 # rows are hours MAX_LAG..end
    y = table.counts[MAX_LAG:].astype(float)
    split = first_test - MAX_LAG

    coefs = np.zeros((table.counts.shape[1], len(FEATURES)))
    for j in range(table.counts.shape[1]):
        coefs[j], *_ = np.linalg.lstsq(X[:split, j, :], y[:split, j], rcond=None)
    linear = np.clip(np.einsum("rzf,zf->rz", X[split:], coefs), 0, None)

    return ForecastResult(
        zone_ids=table.zone_ids,
        hour_starts=table.hour_starts()[first_test:],
        actual=table.counts[first_test:].astype(float),
        predictions={
            "historical average": X[split:, :, 4],
            "last hour": X[split:, :, 1],
            "linear model": linear,
        },
        coefficients=coefs,
    )
