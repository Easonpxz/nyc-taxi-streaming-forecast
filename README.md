# Taxi Trip Forecasting with a Streaming Data Pipeline

An SI 507 capstone project. The pipeline replays NYC Yellow Taxi trips in pickup-time order, updates per-zone features as each trip arrives, and predicts next-hour pickup counts for each taxi zone. The monthly files are historical, so the "stream" is a chronological replay, not a live feed.

The core data-structure question is how to keep sliding-window pickup counts per zone. The project compares two approaches on the same replayed events:

- **List scan:** store events in a list and rescan the window for each query.
- **Hash map of deques:** a dictionary keyed by `PULocationID`, each value a deque of recent pickup times that is updated incrementally.

They are compared on processing time, memory use, and whether their counts match.

## Data

| Dataset | Files | Columns used |
|---|---|---|
| [NYC TLC Yellow Taxi Trip Records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) | `yellow_tripdata_2025-03.parquet`, `2025-04`, `2025-05` | `tpep_pickup_datetime`, `PULocationID` |
| TLC Taxi Zone Lookup Table | `data/taxi_zone_lookup.csv` (included) | `LocationID`, `Borough`, `Zone`, `service_zone` |

- **Study period:** March to May 2025. March and April are used for training, and May is held out as a chronological test set. This period avoids the New Year holidays and the first weeks after congestion pricing began in January 2025.
- **Cleaning:** records are dropped if their pickup time is missing or falls outside the file's month, or if their pickup zone is 264/265 (Unknown/N/A) or not in the lookup table.
- **Limitations:** Yellow Taxi records exclude Uber/Lyft and green taxi trips. They count completed pickups, so they cannot measure unmet passenger demand.

The trip files are not committed (see `.gitignore`). Download them with:

```sh
./download_trips.sh
```

## Usage

Requires Python 3.10+ and `pyarrow`.

```sh
pip install -r requirements.txt
python3 load_zones.py     # validate the zone lookup table
python3 load_trips.py     # validate and summarise the March-May 2025 trips
```

## Status

| Component | Status |
|---|---|
| Zone lookup loader and validation (`load_zones.py`) | Done |
| Trip download and validation (`download_trips.sh`, `load_trips.py`) | Done |
| Chronological replay with a `(t - 1 hour, t]` window | Planned |
| List scan vs. hash-map-of-deques benchmark | Planned |
| Lagged features, hourly forecast, and comparison with a historical-average baseline | Planned |
