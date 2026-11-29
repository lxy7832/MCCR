"""Prepare STHGCN records from the GETNext NYC splits in a smoke workspace."""

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

from read_raw_data import read_raw_data

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from poi_core.sthgcn_record_functions import id_encode, ignore_first, only_keep_last, remove_unseen_user_poi


def prepare(data_path: Path, output: Path, max_users: int) -> None:
    tables = read_raw_data(data_path, "nyc")
    users = tables["train"]["user_id"].drop_duplicates().head(max_users)
    frame = pd.concat(
        [
            table.loc[table["user_id"].isin(users)].assign(SplitTag=tag)
            for table, tag in zip(tables.values(), ("train", "validation", "test"))
        ],
        ignore_index=True,
    ).rename(
        columns={
            "user_id": "UserId", "POI_id": "PoiId", "POI_catid": "PoiCategoryId",
            "POI_catid_code": "PoiCategoryCode", "POI_catname": "PoiCategoryName",
            "latitude": "Latitude", "longitude": "Longitude", "timezone": "TimezoneOffset",
            "UTC_time": "UTCTime", "local_time": "UTCTimeOffset",
        }
    )
    frame["UTCTimeOffset"] = pd.to_datetime(frame["UTCTimeOffset"], errors="raise", utc=True).dt.tz_localize(None)
    frame["UTCTimeOffsetEpoch"] = (frame["UTCTimeOffset"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    frame["UTCTimeOffsetWeekday"] = frame["UTCTimeOffset"].dt.weekday
    frame["UTCTimeOffsetHour"] = frame["UTCTimeOffset"].dt.hour
    frame["trajectory_id"] = frame["trajectory_id"].astype(str)
    frame["pseudo_session_trajectory_id"] = frame["trajectory_id"]
    frame["UserRank"] = frame.groupby("UserId")["UTCTimeOffset"].rank(method="first")
    frame = frame.sort_values(["UserId", "UTCTimeOffset"], kind="stable")
    frame["check_ins_id"] = frame["UTCTimeOffset"].rank(method="first").astype(int) - 1
    id_encode(frame, frame, "pseudo_session_trajectory_id")
    train = frame.loc[frame["SplitTag"] == "train"].copy()
    columns = ("PoiId", "PoiCategoryId", "UserId", "UTCTimeOffsetHour", "UTCTimeOffsetWeekday")
    encoders, padding = zip(*(id_encode(train, frame, name) for name in columns))

    records = remove_unseen_user_poi(only_keep_last(ignore_first(frame)))
    if any(records[name].empty for name in ("train_sample", "validate_sample", "test_sample")):
        raise ValueError("The selected upstream users must supply usable queries in all three splits")
    output.mkdir(parents=True, exist_ok=False)
    for name, record in records.items():
        record.to_csv(output / f"{name}.csv", index=False)
    with (output / "label_encoding.pkl").open("wb") as stream:
        pickle.dump([*encoders, *padding], stream)
    report = {"mode": "smoke", "reference_equivalence_tested": False,
              "counts": {name: len(record) for name, record in records.items()}}
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-users", type=int, required=True)
    args = parser.parse_args()
    if args.max_users < 1:
        parser.error("--max-users must be positive")
    prepare(args.data_path, args.output, args.max_users)

