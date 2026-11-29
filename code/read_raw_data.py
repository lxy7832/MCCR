"""Read the pinned upstream check-in tables without generated project assets."""

import argparse
import json
from pathlib import Path

import pandas as pd


MAIN5_CITIES = ("melbourne", "palembang", "sydney", "tangerang", "tokyo")


def read_raw_data(data_path: Path, city: str) -> dict[str, pd.DataFrame]:
    """Load upstream splits for NYC or the single unpartitioned Main5 table."""
    city = city.lower()
    if city == "nyc":
        paths = {
            split: data_path / "NYC" / f"NYC_{split}.csv"
            for split in ("train", "val", "test")
        }
        identifiers = ("user_id", "POI_id", "POI_catid", "trajectory_id")
        timestamp = "UTC_time"
    elif city in MAIN5_CITIES:
        paths = {"checkins": data_path / "Main5" / f"{city}_checkins.csv"}
        identifiers = ("user_id", "venue_id", "venue_category_id", "trail_id")
        timestamp = "timestamp"
    else:
        raise ValueError(f"Unsupported city: {city}")

    required = {*identifiers, timestamp, "latitude", "longitude"}
    tables = {}
    for split, path in paths.items():
        frame = pd.read_csv(path, dtype={name: "string" for name in identifiers})
        missing = required.difference(frame.columns)
        if missing or frame.empty:
            raise ValueError(f"Invalid check-in table {path}; missing columns: {sorted(missing)}")
        tables[split] = frame
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--city", choices=("nyc", *MAIN5_CITIES), required=True)
    options = parser.parse_args()
    tables = read_raw_data(options.data_path, options.city)
    print(json.dumps({split: len(table) for split, table in tables.items()}))


if __name__ == "__main__":
    main()
