"""Tests for the forecasting features and models."""
from datetime import datetime

import numpy as np

from taxi_forecast.forecast import MAX_LAG, feature_matrix, fit_and_forecast, profile_table, weekday_hour
from taxi_forecast.pipeline import HourlyTable

START = int((datetime(2025, 3, 3) - datetime(1970, 1, 1)).total_seconds())   # a Monday, 00:00


def table_with(counts):
    return HourlyTable(START, np.arange(1, counts.shape[1] + 1), counts)


def test_weekday_and_hour_of_known_time():
    weekday, hour = weekday_hour(np.array([START, START + 3600 * 24 * 6 + 3600 * 17]))
    assert weekday.tolist() == [0, 6] and hour.tolist() == [0, 17]


def test_features_use_only_earlier_hours():
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 50, size=(600, 3))
    profile = profile_table(table_with(counts), np.arange(400))
    h = 300
    changed = counts.copy()
    changed[h:] += 1000                       # alter the target hour and everything after it
    before = feature_matrix(table_with(counts), profile)
    after = feature_matrix(table_with(changed), profile)
    assert np.array_equal(before[: h - MAX_LAG + 1], after[: h - MAX_LAG + 1])


def test_profile_ignores_test_rows():
    rng = np.random.default_rng(1)
    counts = rng.integers(0, 50, size=(600, 2))
    changed = counts.copy()
    changed[400:] = 0
    train = np.arange(400)
    assert np.array_equal(profile_table(table_with(counts), train), profile_table(table_with(changed), train))


def test_perfect_weekly_pattern_is_forecast_exactly():
    week = np.random.default_rng(2).integers(0, 30, size=(168, 4))
    counts = np.tile(week, (6, 1))            # six identical weeks
    result = fit_and_forecast(table_with(counts), START + 4 * 168 * 3600)
    metrics = result.metrics()
    assert metrics["historical average"]["MAE"] < 1e-9
    assert metrics["linear model"]["MAE"] < 1e-6
    assert all((p >= 0).all() for p in result.predictions.values())
