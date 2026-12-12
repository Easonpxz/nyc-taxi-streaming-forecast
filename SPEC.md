# SPEC: Taxi Trip Forecasting with a Streaming Data Pipeline

## 1. What the system claims to do

**Purpose.** Replay three months of NYC Yellow Taxi pickups in the order they happened, keep a running count of pickups per taxi zone over the last hour as each trip arrives, and use those counts to forecast how many pickups each zone will have in the next hour.

**Inputs.**
- The TLC Yellow Taxi trip files for March, April and May 2025 (Parquet; downloaded by `python -m taxi_forecast.fetch`).
- The TLC Taxi Zone Lookup Table (CSV, included in `data/`).

**Outputs.**
- A cleaned, time-sorted stream of 12,679,678 pickups (`data/trips_clean.npz`).
- An hourly table of pickups for 2,208 hours × 263 zones, produced by replaying the stream through `ZoneWindowCounter` and taking a snapshot at every hour boundary (`data/hourly_counts.npz`).
- Next-hour forecasts for every zone and every hour of May 2025, with mean absolute error (MAE) and root mean squared error (RMSE) for a linear model and two baselines.
- A Streamlit app with four views: zone explorer, live replay, forecasts and benchmark.

**Results when this spec was written** (`python -m taxi_forecast.build`, May 2025 test month, per zone-hour):

| Forecast | MAE | RMSE |
|---|---|---|
| Historical average (zone × weekday × hour, from March–April) | 5.13 | 15.67 |
| Last hour (persistence) | 6.28 | 18.35 |
| Per-zone linear model | **4.66** | **13.78** |

## 2. Data contract

### TLC Yellow Taxi Trip Records
- **Source:** NYC Taxi & Limousine Commission, <https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>. Files: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-{03,04,05}.parquet`.
- **Fields used:** `tpep_pickup_datetime` (timestamp) and `PULocationID` (integer zone ID). All other columns are never read.
- **Cleaning** (`taxi_forecast/data.py::clean_month`). A record is dropped if:
  - its pickup time is missing or falls outside the calendar month of its file (64 records in total), or
  - its zone is 264/265 (Unknown/N/A) or is not in the lookup table (27,913 records in total).

  | Month | Rows | Kept |
  |---|---|---|
  | March 2025 | 4,145,257 | 4,135,989 |
  | April 2025 | 3,970,553 | 3,961,555 |
  | May 2025 | 4,591,845 | 4,582,134 |

- **Transform:** pickup times are converted to integer seconds, all three months are concatenated and sorted by pickup time (stable sort), and the result is cached.
- **Assumptions:**
  - Pickup timestamps are naive New York local times. No time-zone conversion is done. On March 9, 2025, the hour 02:00–03:00 does not exist because of daylight saving time, so its row is 0 for every zone.
  - Each row is one completed trip. The data counts **recorded pickups**, not passenger demand: unmet demand, Uber/Lyft and green taxis are not included.
  - The schema matches the TLC 2025 data dictionary. Columns added in 2025, such as `cbd_congestion_fee`, are ignored.
  - TLC may revise published files. The numbers above are for the files downloaded on December 6, 2026.

### TLC Taxi Zone Lookup Table
- **Source:** `https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv`, included as `data/taxi_zone_lookup.csv`.
- **Fields used:** `LocationID`, `Borough`, `Zone`, `service_zone`.
- **Checks:** all four columns must exist, and the IDs must be unique (265 rows). IDs 264 and 265 are treated as unknown and are never a valid pickup zone, which leaves 263 zones. 260 of them have at least one pickup in the study period.

## 3. DS&A decision

**Problem.** As each pickup arrives in time order, report how many pickups its zone had in the window `[now − 1 h, now]`. At every hour boundary, also report the window count for all zones. During the replay the clock only moves forward.

**Chosen: a hash map of deques** (`ZoneWindowCounter`), a `dict` from zone ID to a `deque` of that zone's pickup times in ascending order. Adding a pickup appends it to the zone's deque. Before a count is read, expired times (`< now − 1 h`) are popped from the left of that zone's deque.

**Alternative: a single list that is scanned on every query** (`ListScanCounter`). Every pickup is appended to one list. To answer a query, the counter walks backwards from the newest pickup and stops at the first time outside the window.

**Why the choice matters for correctness.** The window moves even when a zone receives no pickups, so a zone that has gone quiet must drop to zero. With per-zone deques it is easy to forget to expire a zone that has not received a new pickup. `ZoneWindowCounter` therefore expires on every read, not only on add. `tests/test_window.py::test_oracle_check_catches_counter_that_forgets_idle_zones` shows that a counter with exactly this bug passes a stream where every zone stays busy, and fails the brute-force comparison on random streams that contain pauses. The list scan cannot have this bug, but it must stop at the window's lower edge, which is inclusive. Both counters are tested against a brute-force oracle.

**Why the choice matters for performance.** Let K be the number of pickups from **all** zones in the last hour (from 212 in the quietest hour to 14,017 in the busiest, median 6,332), Z the number of zones (263), and N the number of pickups replayed so far.

| Operation | Hash map of deques | List scan |
|---|---|---|
| `add(time, zone)` | amortised O(1) | O(1) |
| `count(zone)` | amortised O(1) (pop expired, then `len`) | O(K) (scan back to the window edge) |
| `counts()`, the hourly snapshot | O(Z + expired) | O(K) |
| Memory | O(K + Z) | O(N): nothing is ever removed |
| Replaying n pickups with a count after each | O(n) | O(n · K) |

**Where the two behave differently** (`taxi_forecast/benchmark.py`, the same 20,000 pickups fed to both, each pickup followed by a count for its zone):

| Start of replay | Average K during the run | Hash map of deques | List scan |
|---|---|---|---|
| Tuesday April 8, 18:00 (evening rush; 20,000 pickups span 2.3 h) | about 6,700 | 0.013 s | 8.7 s |
| Sunday April 6, 04:00 (quiet; 20,000 pickups span 7.3 h) | about 3,000 | 0.013 s | 3.9 s |

The list scan's time grows with K: the average K is 2.2 times larger in the evening run, and so is the list scan's time (8.7 s vs. 3.9 s). It is slowest exactly when the city is busiest. The deque map's cost per pickup does not depend on K.

Peak memory with only adds, starting Sunday April 6 at 04:00:

| Pickups | Hash map of deques | List |
|---|---|---|
| 5,000 | 143 KiB | 83 KiB |
| 20,000 | 181 KiB | 338 KiB |
| 200,000 | 227 KiB | 3,172 KiB |
| 1,000,000 | 266 KiB | 16,502 KiB |

For small inputs, below roughly 10,000 pickups, the list uses less memory, because every zone's deque carries a fixed overhead. Beyond that the list grows linearly while the deque map stays flat. The full replay of 12.7 million pickups takes about 7 seconds with the deque map. The list scan with a count after every pickup would need on the order of 10¹⁰ steps, so it is run only on samples.

## 4. Falsification line

The system does not meet this spec if, for any taxi zone and any hour from March 1 to May 31, 2025, the hourly pickup count produced by replaying the cleaned trips through `ZoneWindowCounter` differs from the number of cleaned trips whose pickup time falls in that hour.

This is checked by `tests/test_pipeline.py::test_falsification_line_on_real_data`, which compares all 2,208 × 263 cells against a direct count. The same comparison runs on random synthetic streams in `test_replay_equals_direct_count`, and `python -m taxi_forecast.build` stops with an error if it ever fails.

## Limitations (not guaranteed)
- The stream is a replay of historical files, not a live feed. The pipeline assumes pickups arrive in time order, and both counters reject a pickup earlier than the current clock.
- Forecasts are evaluated on a single test month, and the error is dominated by the busiest zones. No confidence intervals are produced.
- The historical-average feature for March–April training rows is computed from those same months, so training rows see a slightly optimistic version of that feature. Test rows (May) only use March–April averages.
- The daylight-saving gap on March 9, 2025 is shown as an hour with zero pickups rather than as a missing hour.
