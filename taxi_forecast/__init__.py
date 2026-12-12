"""Taxi Trip Forecasting with a Streaming Data Pipeline.

Modules:
    data       load and clean the TLC zone table and Yellow Taxi trip files
    window     sliding-window pickup counters (hash map of deques vs. list scan)
    pipeline   chronological replay that turns trips into an hourly count table
    forecast   lag features, historical-average baseline, per-zone linear model
    benchmark  time / memory / correctness comparison of the two counters
    build      command that runs the whole pipeline and caches its outputs
    fetch      command that downloads the trip files
"""
