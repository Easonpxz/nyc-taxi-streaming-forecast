# AI Log

This log records how I used OpenAI Codex and Anthropic Claude for my SI 507 capstone, *Taxi Trip Forecasting with a Streaming Data Pipeline*. The prompts below are summarized.

## 2026-10-13 — Project ideas and scope (OpenAI Codex)

### What I asked the model to do

- Suggest capstone topics that connect data engineering and machine learning engineering. After I chose the taxi project, clarify whether Yellow Taxi records include ride-hailing trips and draft the three-paragraph ideas document.

### What the model produced

- A proposal to replay NYC Yellow Taxi pickups chronologically and predict hourly pickup counts by zone. It suggested comparing repeated list scans with a hash map of per-zone deques and identified the NYC TLC monthly trip files and zone lookup table.

### What I kept, what I changed, and why

- I chose the taxi project because it gave me a working pipeline that joins data processing and forecasting. I kept the two counting approaches for the performance and correctness comparison and scoped the outcome to recorded Yellow Taxi pickups.

## 2026-12-05 to 2026-12-06 — Check-in draft and first prototype (OpenAI Codex)

### What I asked the model to do

- Turn my taxi-project idea into the proposal/check-in and create a small prototype that could produce real progress output. I also asked how to identify the exact trip files and which repository link to include.

### What the model produced

- An initial check-in PDF and editable Markdown, a README, and `load_zones.py`. It downloaded the TLC lookup CSV, checked its fields and unique `LocationID` values, and ran the script successfully on all 265 zone records.

### What I kept, what I changed, and why

- I carried the zone lookup and its validation forward. The first draft reported the working lookup prototype and described replay and forecasting as planned work. The next check-in revision added the exact March–May trip files, the repository URL, and trip-cleaning output.

## 2026-12-06 — Repository setup and trip-data validation (Claude, Anthropic)

### What I asked the model to do

- Review the check-in as I added the repository and exact data files. Help me set up the project in GitHub Desktop, write the trip download and validation scripts, and explain the Confirmation section.

### What the model produced

- `download_trips.sh`, `load_trips.py`, an updated README, and changes to `build_checkin.py`. It ran the loader on the March–May 2025 trip files and regenerated the check-in PDF with the actual cleaning counts. It flagged a reference to Section 6.2 in the draft confirmation that did not match the Final Deliverables document.

### What I kept, what I changed, and why

- I chose the repository name `nyc-taxi-streaming-forecast` and kept the repository in its own folder so the surrounding working files would stay outside the submission. I chose March and April 2025 for training and May for chronological evaluation.
- I kept the filters for missing or out-of-month pickup timestamps and for zone IDs 264, 265, or absent from the lookup. The validation run retained 12,679,678 pickups. I updated the confirmation because the Final Deliverables document already answered the question in the draft.

## 2026-12-11 — Final implementation (Claude, Anthropic)

### What I asked the model to do

- Implement the final deliverables, including the source package and domain classes, two window counters, historical replay, next-hour forecasting, a benchmark, a pytest suite, a Streamlit app, `SPEC.md`, and the README.

### What the model produced

- The `taxi_forecast` package, including `ZoneWindowCounter` and `ListScanCounter`, hourly replay, a per-zone linear forecast with two baselines, the benchmark, and the fetch and build commands. It also produced the four-tab Streamlit app, 38 pytest cases, and the documentation.
- During its review, Claude removed pandas `.style` to avoid a Jinja2 dependency, moved input-list conversion outside the benchmark's memory tracing, and recomputed the sliding-window sizes reported in `SPEC.md` from the trip data.

### What I kept, what I changed, and why

- The final implementation uses a hash map of deques for replay and retains the list scan as a benchmark comparison. The tests cover expiry in zones that stop receiving pickups and compare the full replay against independently bucketed hourly counts.
- The forecast comparison uses a last-hour baseline and a historical average by zone, weekday, and hour. The March–April training split and the May holdout let all three methods be compared on the same later period.

## 2026-12-12 — AI log and verification (OpenAI Codex)

### What I asked the model to do

- Use the final project files to write `AI_LOG.md`.

### What the model produced

- This revision consolidates the earlier Codex work and the two Claude sessions. Codex ran the test suite and confirmed that all 38 tests passed, including the real-data comparison of all 2,208 hours across 263 zones. It also reproduced the May forecast metrics from the saved hourly table. The linear model's MAE was 4.66 pickups per zone-hour, compared with 5.13 for the historical average and 6.28 for the last-hour baseline.

### What I kept, what I changed, and why

- This revision keeps the existing record of Claude's implementation work and adds the earlier Codex contributions and the latest verification results. The implementation entry describes the choices visible in the final code and tests.
