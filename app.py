"""Streamlit interface: four ways to explore NYC Yellow Taxi pickups, March-May 2025.

Run with:  streamlit run app.py   (after python -m taxi_forecast.build)

    Zone explorer  hourly and weekly pickup patterns for one zone
    Live replay    replay a day through ZoneWindowCounter and watch the
                   rolling one-hour counts (uses the SPEC data structure)
    Forecasts      next-hour forecasts for May vs. the actual pickups
    Benchmark      hash map of deques vs. list scan on the same pickups
"""
from datetime import date, datetime, time, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from taxi_forecast import benchmark
from taxi_forecast.build import HOURLY_FILE, load_table, study_bounds
from taxi_forecast.data import load_study_period, load_zones, to_seconds
from taxi_forecast.forecast import FEATURES, fit_and_forecast, weekday_hour
from taxi_forecast.window import HOUR, ZoneWindowCounter

FIRST_DAY, LAST_DAY = date(2025, 3, 1), date(2025, 5, 31)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="NYC Taxi Streaming Forecast", layout="wide")


@st.cache_resource
def zones():
    return load_zones()


@st.cache_resource
def hourly():
    return load_table()


@st.cache_resource
def stream():
    return load_study_period()[0]


@st.cache_resource
def forecasts():
    return fit_and_forecast(hourly(), study_bounds()[2])


def label(zone_id):
    z = zones()[int(zone_id)]
    return f"{z['Zone']} ({z['Borough']}) [{zone_id}]"


def zone_picker(key, default=161):
    ids = [int(z) for z in hourly().zone_ids]
    return st.selectbox("Zone", ids, index=ids.index(default), format_func=label, key=key)


def to_datetime(seconds):
    return pd.to_datetime(np.asarray(seconds), unit="s")


st.title("Taxi Trip Forecasting with a Streaming Data Pipeline")
st.caption("NYC TLC Yellow Taxi pickups, March to May 2025. Times are New York local time.")

if not HOURLY_FILE.exists():
    st.error("No pipeline output yet. Run `python -m taxi_forecast.fetch` and then "
             "`python -m taxi_forecast.build`, then reload this page.")
    st.stop()

explore, replay, forecast, bench = st.tabs(["Zone explorer", "Live replay", "Forecasts", "Benchmark"])

# --- 1. Zone explorer -------------------------------------------------------
with explore:
    table = hourly()
    zone = zone_picker("explore")
    counts = table.column(zone)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pickups, Mar-May", f"{int(counts.sum()):,}")
    c2.metric("Busiest hour", f"{int(counts.max()):,} pickups",
              to_datetime(table.hour_starts()[counts.argmax()]).strftime("%a %b %d, %H:00"), delta_color="off")
    c3.metric("Hours with zero pickups", f"{(counts == 0).mean():.0%}")

    daily = pd.Series(counts, index=to_datetime(table.hour_starts())).resample("D").sum()
    st.subheader("Pickups per day")
    st.line_chart(daily, y_label="pickups")

    weekday, hour = weekday_hour(table.hour_starts())
    grid = pd.DataFrame({"weekday": weekday, "hour": hour, "pickups": counts})
    grid = grid.groupby(["weekday", "hour"], as_index=False)["pickups"].mean()
    grid["day"] = grid["weekday"].map(dict(enumerate(WEEKDAYS)))
    st.subheader("Average pickups by weekday and hour")
    st.altair_chart(alt.Chart(grid).mark_rect().encode(
        x=alt.X("hour:O", title="hour of day"),
        y=alt.Y("day:N", sort=WEEKDAYS, title=None),
        color=alt.Color("pickups:Q", title="avg pickups"),
        tooltip=["day", "hour", alt.Tooltip("pickups:Q", format=".1f")],
    ), width="stretch")

# --- 2. Live replay (ZoneWindowCounter) -------------------------------------
with replay:
    st.write("Replays one day's pickups in time order through `ZoneWindowCounter` "
             "(a hash map of per-zone deques). Each count is the number of pickups in "
             "the hour up to that moment.")
    c1, c2 = st.columns(2)
    day = c1.date_input("Day", date(2025, 4, 8), min_value=FIRST_DAY, max_value=LAST_DAY)
    clock = c2.slider("Stop the clock at", time(0, 0), time(23, 55), time(18, 0), step=timedelta(minutes=5))
    stop = to_seconds(datetime.combine(day, clock))
    day_start = to_seconds(datetime.combine(day, time(0)))

    part = stream().between(day_start - HOUR, stop + 1)
    counter = ZoneWindowCounter(HOUR)
    marks, snapshots = [], []
    next_mark = day_start
    for t, z in zip(part.times.tolist(), part.zones.tolist()):
        while t > next_mark and next_mark <= stop:
            counter.advance(next_mark)
            marks.append(next_mark)
            snapshots.append(counter.counts())
            next_mark += 300
        counter.add(t, z)
    while next_mark <= stop:
        counter.advance(next_mark)
        marks.append(next_mark)
        snapshots.append(counter.counts())
        next_mark += 300
    now_counts = snapshots[-1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Pickups in the last hour, all zones", f"{sum(now_counts.values()):,}")
    c2.metric("Zones with a pickup in the last hour", len(now_counts))
    c3.metric("Pickup times stored in the counter", f"{counter.stored():,}")

    top = sorted(now_counts.items(), key=lambda kv: -kv[1])[:15]
    bars = pd.DataFrame({"zone": [label(z) for z, _ in top], "pickups": [c for _, c in top]})
    st.subheader(f"Top zones, {datetime.combine(day, clock):%a %b %d %H:%M}")
    st.altair_chart(alt.Chart(bars).mark_bar().encode(
        x=alt.X("pickups:Q", title="pickups in the last hour"),
        y=alt.Y("zone:N", sort="-x", title=None),
    ), width="stretch")

    st.subheader("Rolling one-hour count since midnight, top five zones")
    lines = pd.DataFrame({label(z): [s.get(z, 0) for s in snapshots] for z, _ in top[:5]},
                         index=to_datetime(marks))
    st.line_chart(lines, y_label="pickups in the last hour")

# --- 3. Forecasts ------------------------------------------------------------
with forecast:
    result = forecasts()
    st.write("Each forecast is made at the start of an hour using only earlier hours. "
             "Models are fitted on March-April and evaluated on every hour of May.")
    metrics = pd.DataFrame(result.metrics()).T
    st.subheader("Error over all May zone-hours")
    st.dataframe(metrics.round(2))

    zone = zone_picker("forecast")
    j = int(np.searchsorted(result.zone_ids, zone))
    weeks = pd.date_range("2025-05-01", "2025-05-31", freq="7D")
    week = st.select_slider("Week starting", options=list(weeks), format_func=lambda d: d.strftime("%b %d"))
    idx = to_datetime(result.hour_starts)
    shown = (idx >= week) & (idx < week + pd.Timedelta(days=7))
    frame = pd.DataFrame({"actual": result.actual[shown, j],
                          **{name: pred[shown, j] for name, pred in result.predictions.items()}},
                         index=idx[shown])
    st.line_chart(frame, y_label="pickups per hour")

    zone_err = pd.DataFrame({name: result.zone_mae(name) for name in result.predictions},
                            index=[label(z) for z in result.zone_ids])
    c1, c2 = st.columns(2)
    c1.subheader("This zone")
    c1.dataframe(pd.DataFrame({"MAE in May": zone_err.iloc[j]}).round(2))
    c1.dataframe(pd.DataFrame({"linear model weight": result.coefficients[j]}, index=FEATURES).round(3))
    c2.subheader("Zones with the largest linear-model error")
    c2.dataframe(zone_err.sort_values("linear model", ascending=False).head(10).round(2))

# --- 4. Benchmark -------------------------------------------------------------
with bench:
    st.write("Both counters receive the same pickups in time order. After each pickup they "
             "report that zone's one-hour count. The list scan has to walk back over every "
             "pickup in the last hour, from all zones, so it slows down when the city is busy.")
    presets = {
        "Weekday evening rush (Tue Apr 8, 18:00)": datetime(2025, 4, 8, 18),
        "Sunday early morning (Sun Apr 6, 04:00)": datetime(2025, 4, 6, 4),
    }
    c1, c2 = st.columns(2)
    choice = c1.radio("Start replay at", list(presets))
    n = c2.slider("Number of pickups", 1000, 20000, 5000, step=1000)
    if st.button("Run benchmark"):
        part = stream().between(to_seconds(presets[choice]), to_seconds(datetime(2025, 6, 1)))
        part = type(part)(part.times[:n], part.zones[:n])
        with st.spinner("Running both counters (the list scan can take several seconds)..."):
            rows, match = benchmark.run(part)
        span = (part.times[-1] - part.times[0]) / 60
        st.write(f"{n:,} pickups covering {span:.0f} minutes.")
        st.dataframe(pd.DataFrame([{
            "counter": r.counter,
            "total milliseconds": 1e3 * r.seconds,
            "microseconds per pickup": 1e6 * r.seconds / r.pickups,
            "peak memory (KiB)": r.peak_kib,
            "pickup times stored at end": r.stored_at_end,
        } for r in rows]).set_index("counter").round(1))
        if match:
            st.success("Both counters returned identical counts for every pickup.")
        else:
            st.error("The counters disagree: at least one is wrong.")
