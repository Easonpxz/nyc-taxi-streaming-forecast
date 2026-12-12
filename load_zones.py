"""Validate the TLC taxi zone lookup table and summarise it by borough.

Usage: python load_zones.py
"""
from collections import Counter

from taxi_forecast.data import load_zones


def main():
    zones = load_zones()
    print(f"Loaded {len(zones)} taxi zone records.")
    print(f"Hash-map index: {len(zones)} unique LocationID keys.")
    for borough, count in sorted(Counter(z["Borough"] for z in zones.values()).items()):
        print(f"  {borough}: {count}")


if __name__ == "__main__":
    main()
