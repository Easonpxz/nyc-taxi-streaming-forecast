# Taxi Trip Forecasting with a Streaming Data Pipeline

An SI 507 capstone project. The pipeline replays NYC Yellow Taxi pickups from March to May 2025 in the order they happened. As each pickup arrives, it updates a sliding one-hour count for that taxi zone, using a hash map of per-zone deques (`ZoneWindowCounter`). The counts are turned into an hourly table, which feeds next-hour forecasts for every zone. The design, data contract, complexity analysis and falsification line are in [SPEC.md](SPEC.md).

## Quick start

Requires Python 3.10 or newer and about 400 MB of free disk space (215 MB of trip files plus caches). Run these commands from a terminal:

```sh
git clone https://github.com/Easonpxz/nyc-taxi-streaming-forecast.git
cd nyc-taxi-streaming-forecast
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m taxi_forecast.fetch        # downloads 3 trip files from NYC TLC (about 215 MB)
python -m taxi_forecast.build        # cleans, replays and forecasts (about 10 s)
pytest                               # runs the test suite
streamlit run app.py                 # opens the app at http://localhost:8501
```

If `python -m taxi_forecast.fetch` fails with a certificate error (common with python.org installs on macOS), run `./download_trips.sh` instead, which uses `curl`, or run the `Install Certificates.command` file that comes with Python.

`pytest` also works before the data is downloaded. The one test that needs the real trips, `test_falsification_line_on_real_data`, is then skipped.

## What you can do in the app

| Tab | What it shows |
|---|---|
| **Zone explorer** | Daily pickups and an average weekday × hour heatmap for any zone |
| **Live replay** | Pick a day and a time. The day's pickups are replayed through `ZoneWindowCounter`, and the app shows the top zones by pickups in the last hour plus their rolling counts since midnight |
| **Forecasts** | May 2025 forecasts against actual pickups for any zone and week, overall and per-zone errors, and the linear model's weights |
| **Benchmark** | Runs the hash map of deques and the list scan on the same pickups (rush hour or early morning) and compares time, memory and whether every count matches |

## Results

Next-hour forecast error over every zone-hour of May 2025, with models fitted on March–April:

| Forecast | MAE | RMSE |
|---|---|---|
| Historical average | 5.13 | 15.67 |
| Last hour | 6.28 | 18.35 |
| Per-zone linear model | **4.66** | **13.78** |

The hash map of deques handles the full 12.7 million pickups in about 7 seconds. On 20,000 rush-hour pickups it takes 0.013 s, against 8.7 s for the list scan, and both return the same counts (see SPEC.md §3).

## Project layout

```
taxi_forecast/
  data.py       load and clean the zone table and trip files; TripStream
  window.py     ZoneWindowCounter (chosen) and ListScanCounter (alternative)
  pipeline.py   chronological replay into an HourlyTable; direct count for checking
  forecast.py   lag features, baselines, per-zone linear model
  benchmark.py  time / memory / correctness comparison of the two counters
  build.py      python -m taxi_forecast.build
  fetch.py      python -m taxi_forecast.fetch
app.py          Streamlit interface
tests/          pytest suite (window, pipeline, data, forecast)
load_zones.py   prints a summary of the zone table
load_trips.py   prints the cleaning summary for each month
data/           taxi_zone_lookup.csv (committed); trip files and caches are downloaded/generated
```

## Data

- **Trips:** NYC TLC Yellow Taxi Trip Records, March–May 2025 (`yellow_tripdata_2025-03.parquet` to `2025-05`). Only `tpep_pickup_datetime` and `PULocationID` are used. Source: <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>
- **Zones:** TLC Taxi Zone Lookup Table, included as `data/taxi_zone_lookup.csv`.

The records count completed Yellow Taxi pickups. They do not include Uber/Lyft or green taxis, and they cannot measure unmet demand. The monthly files are historical, so "streaming" here means a chronological replay, not a live feed.

## AI use

See [AI_LOG.md](AI_LOG.md).
