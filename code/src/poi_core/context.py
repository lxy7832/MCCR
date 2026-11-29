from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd


CONTEXT_FEATURE_NAMES = (
    "log_candidate_train_frequency",
    "log_last_poi_transition_count",
    "log_last_poi_transition_probability",
    "log_last3_transition_support",
    "log_last5_transition_support",
    "candidate_in_visible_history",
    "log_user_candidate_visit_count",
    "log_user_candidate_category_visit_count",
    "log_time_slot_train_frequency",
    "log_weekday_train_frequency",
    "log_last_distance_km",
    "log_min_last3_distance_km",
    "log_mean_last3_distance_km",
    "log_last_category_candidate_category_probability",
    "category_compatibility",
)

# Context15 的列顺序必须固定。后续 StandardScaler、MLP 输入和消融索引都
# 依赖这一顺序；任何“为了可读性”而交换列的行为都会改变实验语义。


def _context_from_row(train_df: pd.DataFrame, row, pois: np.ndarray, cats: np.ndarray) -> dict:
    return {
        "user": int(train_df.iloc[int(row.sample_id)].UserId),
        "last_poi": int(pois[-1]),
        "visible_pois": pois,
        "visible_categories": cats,
        "time_slot": int(row.UTCTimeOffsetHour) if np.isfinite(row.UTCTimeOffsetHour) else -1,
        "weekday": int(row.UTCTimeOffsetWeekday) if np.isfinite(row.UTCTimeOffsetWeekday) else -1,
        "trajectory_group": int(train_df.iloc[int(row.sample_id)].query_pseudo_session_trajectory_id),
    }


def build_query_context(train_df: pd.DataFrame, sample_df: pd.DataFrame, ids: np.ndarray, city: str = "") -> list[dict | None]:
    """Research implementation."""
    nyc = city.lower() in {"nyc", "foursquare-nyc", "foursquare_nyc"}
    needed = [
        "check_ins_id", "pseudo_session_trajectory_id", "pseudo_session_trajectory_rank",
        "UTCTimeOffsetEpoch", "UTCTimeOffsetWeekday", "UTCTimeOffsetHour",
    ]
    q = train_df.reset_index(names="sample_id").merge(
        sample_df[needed], on="check_ins_id", how="left", validate="one_to_one", suffixes=("_query", "_sample")
    ).sort_values("sample_id")
    groups = {
        int(key): group.sort_values(["pseudo_session_trajectory_rank", "UTCTimeOffsetEpoch", "check_ins_id"])
        for key, group in sample_df.groupby("pseudo_session_trajectory_id", sort=False)
    }
    wanted = set(np.asarray(ids, dtype=np.int64).tolist())
    contexts: list[dict | None] = [None] * len(train_df)
    for row in q.itertuples(index=False):
        sid = int(row.sample_id)
        if sid not in wanted:
            continue
        group = groups[int(row.pseudo_session_trajectory_id_sample)]
        prefix = group.loc[group.pseudo_session_trajectory_rank < int(row.pseudo_session_trajectory_rank)]
        if nyc:
            prefix = prefix.loc[prefix.UTCTimeOffsetEpoch <= int(row.UTCTimeOffsetEpoch_query)]
        else:
            prefix = prefix.loc[prefix.UTCTimeOffsetEpoch < int(row.UTCTimeOffsetEpoch_query)]
        if len(prefix) == 0:
            raise RuntimeError(f"empty causal prefix for sample_id={sid}")
        pois = prefix.PoiId.astype(np.int64).to_numpy()
        cats = prefix.PoiCategoryId.fillna(-1).astype(np.int64).to_numpy()
        contexts[sid] = _context_from_row(train_df, row, pois, cats)
    return contexts


def haversine_km(a_lat: float, a_lon: float, b_lat: float, b_lon: float) -> float:
    """Research implementation."""
    if not all(np.isfinite([a_lat, a_lon, b_lat, b_lon])):
        return 0.0
    radius_km = 6371.0
    lat1, lat2 = math.radians(a_lat), math.radians(b_lat)
    dlat = math.radians(b_lat - a_lat)
    dlon = math.radians(b_lon - a_lon)
    z = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(min(1.0, z)))


def compact_context(candidates: np.ndarray, context: dict, stats: dict) -> np.ndarray:
    """Research implementation."""
    hist = context["visible_pois"].astype(int).tolist()
    cats = context["visible_categories"].astype(int).tolist()
    last = int(context["last_poi"])
    user = int(context["user"])
    slot = int(context["time_slot"])
    weekday = int(context["weekday"])
    hist_counts = Counter(hist)
    hist_cat = Counter(cats)
    poi_cat = stats["poi_cat"]
    out_cache = stats.get("trans_out_cache")
    last_out = out_cache.get(last, 0) if out_cache is not None else sum(v for (a, _), v in stats["trans"].items() if a == last)
    last_cat = int(cats[-1]) if cats else -1
    cat_out = stats["out_cat_count"].get(last_cat, 0)
    rows = []
    for candidate0 in candidates.tolist():
        # candidate0 来自同一个冻结 teacher 的稳定降序 Top-K；这里不能
        # 重新排序候选，否则后续 scorer 输出位置将不再与 base score 对齐。
        candidate = int(candidate0)
        candidate_cat = poi_cat.get(candidate, -1)
        last_transition = stats["trans"].get((last, candidate), 0)
        recent3 = sum(stats["trans"].get((int(x), candidate), 0) for x in hist[-3:])
        recent5 = sum(stats["trans"].get((int(x), candidate), 0) for x in hist[-5:])
        distances = [
            haversine_km(
                stats["poi_lat"].get(int(x), 0.0), stats["poi_lon"].get(int(x), 0.0),
                stats["poi_lat"].get(candidate, 0.0), stats["poi_lon"].get(candidate, 0.0),
            )
            for x in hist[-5:]
        ]
        category_probability = (stats["cat_trans"].get((last_cat, candidate_cat), 0) + 1.0) / (cat_out + stats["num_categories"])
        compatibility = (hist_cat.get(candidate_cat, 0) + 1.0) / (len(cats) + stats["num_categories"])
        rows.append([
            math.log1p(stats["poi_freq"].get(candidate, 0)),
            math.log1p(last_transition),
            math.log((last_transition + 1.0) / (last_out + stats["num_poi"])),
            math.log1p(recent3),
            math.log1p(recent5),
            float(candidate in hist_counts),
            math.log1p(stats["user_poi"].get((user, candidate), 0)),
            math.log1p(stats["user_cat"].get((user, candidate_cat), 0)),
            math.log1p(stats["time_freq"].get((slot, candidate), 0)),
            math.log1p(stats["weekday_freq"].get((weekday, candidate), 0)),
            math.log1p(distances[-1] if distances else 0),
            math.log1p(min(distances[-3:]) if distances else 0),
            math.log1p(float(np.mean(distances[-3:])) if distances else 0),
            math.log(category_probability),
            compatibility,
        ])
    return np.asarray(rows, dtype=np.float64)
