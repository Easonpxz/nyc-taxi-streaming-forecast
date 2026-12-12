"""Download the Yellow Taxi trip files for the study period into data/.

Usage: python -m taxi_forecast.fetch
"""
import shutil
import sys
import urllib.request

from .data import DATA_DIR, MONTHS, trip_file

URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for month in MONTHS:
        target = trip_file(month)
        if target.exists() and target.stat().st_size > 0:
            print(f"Already downloaded: {target.name}")
            continue
        partial = target.with_suffix(".part")
        print(f"Downloading {target.name} ...", flush=True)
        try:
            with urllib.request.urlopen(URL.format(month=month)) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
        except Exception as error:   # network or certificate problems
            sys.exit(f"Download failed ({error}). Alternative: ./download_trips.sh (uses curl)")
        partial.replace(target)
    print("Done.")


if __name__ == "__main__":
    main()
