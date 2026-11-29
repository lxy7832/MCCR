import os.path as osp
from zoneinfo import ZoneInfo
import pickle
import pandas as pd
from datetime import datetime
from .sthgcn_record_functions import id_encode,ignore_first,only_keep_last

def preprocess_std(data_path, dataset_name, preprocessed_path):
    train_csv_path = osp.join(data_path, f"{dataset_name}_checkins_train.csv")
    val_csv_path = osp.join(data_path, f"{dataset_name}_checkins_validation.csv")
    test_csv_path = osp.join(data_path, f"{dataset_name}_checkins_test.csv")

    df_train = pd.read_csv(train_csv_path)
    df_val = pd.read_csv(val_csv_path)
    df_test = pd.read_csv(test_csv_path)

    df_train["SplitTag"] = "train"
    df_val["SplitTag"] = "validation"
    df_test["SplitTag"] = "test"

    df = pd.concat([df_train, df_val, df_test])
    df = df.rename(
        columns={
            "user_id": "UserId",
            "venue_id": "PoiId",
            "venue_category_id_code": "PoiCategoryId",
            "venue_category": "PoiCategoryName",
            "venue_city_latitude": "Latitude",
            "venue_city_longitude": "Longitude",
            "trail_id": "pseudo_session_trajectory_id",
        }
    )

    df["trajectory_id"] = df["pseudo_session_trajectory_id"]
    df["UTCTimeOffset"] = df["timestamp"].apply(lambda x: datetime.strptime(x, "%Y-%m-%d %H:%M:%S"))
    # Windows-compatible equivalent of the official POSIX "%s" epoch format.
    df["UTCTimeOffsetEpoch"] = df["UTCTimeOffset"].apply(lambda x: int(x.replace(tzinfo=ZoneInfo("Asia/Shanghai")).timestamp()))
    df["UTCTimeOffsetWeekday"] = df["UTCTimeOffset"].apply(lambda x: x.weekday())
    df["UTCTimeOffsetHour"] = df["UTCTimeOffset"].apply(lambda x: x.hour)
    df["UserRank"] = df.groupby("UserId")["UTCTimeOffset"].rank(method="first")
    df = df.sort_values(by=["UserId", "UTCTimeOffset"], ascending=True)

    # id encoding
    df["check_ins_id"] = df["UTCTimeOffset"].rank(ascending=True, method="first") - 1
    traj_id_le, padding_traj_id = id_encode(df, df, "pseudo_session_trajectory_id")

    df_train = df[df["SplitTag"] == "train"]
    poi_id_le, padding_poi_id = id_encode(df_train, df, "PoiId")
    poi_category_le, padding_poi_category = id_encode(df_train, df, "PoiCategoryId")
    user_id_le, padding_user_id = id_encode(df_train, df, "UserId")
    hour_id_le, padding_hour_id = id_encode(df_train, df, "UTCTimeOffsetHour")
    weekday_id_le, padding_weekday_id = id_encode(df_train, df, "UTCTimeOffsetWeekday")

    # save mapping logic
    with open(osp.join(preprocessed_path, "label_encoding.pkl"), "wb") as f:
        pickle.dump(
            [
                poi_id_le,
                poi_category_le,
                user_id_le,
                hour_id_le,
                weekday_id_le,
                padding_poi_id,
                padding_poi_category,
                padding_user_id,
                padding_hour_id,
                padding_weekday_id,
            ],
            f,
        )

    # ignore the first for train/validate/test and keep the last for validata/test
    df = ignore_first(df)
    df = only_keep_last(df)
    return df
