#!/bin/sh
# Download the NYC TLC Yellow Taxi trip files for the study period (March-May 2025).
set -eu
cd "$(dirname "$0")"
mkdir -p data
for month in 2025-03 2025-04 2025-05; do
  file="data/yellow_tripdata_${month}.parquet"
  if [ -s "$file" ]; then
    echo "Already downloaded: $file"
    continue
  fi
  echo "Downloading $file"
  curl --fail --location --output "$file.part" \
    "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_${month}.parquet"
  mv "$file.part" "$file"
done
