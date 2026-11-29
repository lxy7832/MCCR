from __future__ import annotations

from collections import Counter

import pandas as pd


class OverlayCounter:
    """只覆盖一个 query 被移除后发生变化的统计键。

    `delta` 保存的是移除后的绝对值，而不是加法增量；这是旧
    `make_loo_stats_fast` 与 transition-out cache 的关键约定。
    """
    def __init__(self, base, delta):
        self.base = base
        self.delta = delta

    def get(self, key, default=0):
        return self.delta[key] if key in self.delta else self.base.get(key, default)

    def items(self):
        for key in set(self.base) | set(self.delta):
            value = self.get(key, 0)
            if value:
                yield key, value


def build_train_stats(train_df: pd.DataFrame, sample_df: pd.DataFrame, allowed_groups: set[int], num_pois: int) -> dict:
    """Research implementation."""
    num_pois = int(num_pois)
    if num_pois <= 0:
        raise ValueError(f"num_pois must be positive, got {num_pois}")
    observed_max = int(sample_df.PoiId.max()) + 1
    if observed_max > num_pois:
        raise ValueError(
            "POI id exceeds frozen base predictor output space: "
            f"sample max+1={observed_max}, frozen width={num_pois}"
        )
    df = train_df[train_df["query_pseudo_session_trajectory_id"].astype(int).isin(allowed_groups)].copy()
    meta = sample_df[["check_ins_id", "UTCTimeOffsetWeekday", "UTCTimeOffsetHour"]]
    df = df.merge(meta, on="check_ins_id", how="left", validate="one_to_one")
    poi_freq = Counter(df.PoiId.astype(int).tolist())
    user_poi = Counter(zip(df.UserId.astype(int), df.PoiId.astype(int)))
    user_cat = Counter(zip(df.UserId.astype(int), df.PoiCategoryId.fillna(-1).astype(int)))
    time_freq = Counter(zip(df.UTCTimeOffsetHour.fillna(-1).astype(int), df.PoiId.astype(int)))
    weekday_freq = Counter(zip(df.UTCTimeOffsetWeekday.fillna(-1).astype(int), df.PoiId.astype(int)))
    trans = Counter()
    cat_trans = Counter()
    out_cat_count = Counter()
    for _, group in df.sort_values(["query_pseudo_session_trajectory_id", "UTCTimeOffsetEpoch", "check_ins_id"]).groupby("query_pseudo_session_trajectory_id", sort=False):
        rows = list(group.itertuples(index=False))
        for a, b in zip(rows[:-1], rows[1:]):
            ap, bp = int(a.PoiId), int(b.PoiId)
            ac = int(a.PoiCategoryId) if pd.notna(a.PoiCategoryId) else -1
            bc = int(b.PoiCategoryId) if pd.notna(b.PoiCategoryId) else -1
            trans[(ap, bp)] += 1
            cat_trans[(ac, bc)] += 1
            out_cat_count[ac] += 1
    poi_meta = sample_df.dropna(subset=["PoiId"]).drop_duplicates("PoiId").set_index("PoiId")
    poi_cat = {int(k): int(v) if pd.notna(v) else -1 for k, v in poi_meta.PoiCategoryId.to_dict().items()}
    poi_lat = {int(k): float(v) for k, v in poi_meta.Latitude.to_dict().items() if pd.notna(v)}
    poi_lon = {int(k): float(v) for k, v in poi_meta.Longitude.to_dict().items() if pd.notna(v)}
    return {
        "poi_freq": poi_freq, "user_poi": user_poi, "user_cat": user_cat,
        "time_freq": time_freq, "weekday_freq": weekday_freq,
        "trans": trans, "cat_trans": cat_trans, "out_cat_count": out_cat_count,
        "poi_cat": poi_cat, "poi_lat": poi_lat, "poi_lon": poi_lon,
        "num_categories": max(int(df.PoiCategoryId.nunique()), 1),
        # 字段名称保留为 num_poi，是因为 compact_context 的平滑公式和
        # LOO overlay 都通过它读取 N_p；字段值已经严格等于 frozen

        "stats_rows": len(df), "num_poi": num_pois,
        "num_poi_source": "frozen_base_probability.shape[1]",
    }


def with_transition_cache(stats: dict) -> dict:
    cache = Counter()
    for (source, _), value in stats["trans"].items():
        cache[source] += value
    stats["trans_out_cache"] = cache
    return stats


def prepare_source(train_df: pd.DataFrame, sample_df: pd.DataFrame, allowed_groups: set[int]) -> list[tuple]:
    """预先生成 LOO 所需的有序事件表，并保留原 train 行索引。"""
    meta = sample_df[["check_ins_id", "UTCTimeOffsetWeekday", "UTCTimeOffsetHour"]]
    keep = train_df[train_df.query_pseudo_session_trajectory_id.astype(int).isin(allowed_groups)].copy()
    keep["source_index_e36"] = keep.index.to_numpy()
    keep = keep.merge(meta, on="check_ins_id", how="left", validate="one_to_one")
    keep = keep.sort_values(["query_pseudo_session_trajectory_id", "UTCTimeOffsetEpoch", "check_ins_id", "source_index_e36"])
    return [
        (
            int(row.source_index_e36), int(row.query_pseudo_session_trajectory_id), int(row.PoiId), int(row.UserId),
            int(row.PoiCategoryId) if pd.notna(row.PoiCategoryId) else -1,
            int(row.UTCTimeOffsetHour) if pd.notna(row.UTCTimeOffsetHour) else -1,
            int(row.UTCTimeOffsetWeekday) if pd.notna(row.UTCTimeOffsetWeekday) else -1,
        )
        for row in keep.itertuples(index=False)
    ]


def make_loo_stats_fast(train_df, sample_df, allowed_groups, sid, full, source, source_pos):
    """精确复制正式一行排除式 LOO 统计。

    对当前 query：
    - 减去它对 POI、用户-POI、用户-类别、时间和星期计数的贡献；
    - 删除它与前后事件形成的旧相邻转移；
    - 若前后事件仍相邻，则补回前到后的新转移；
    - 同步更新类别转移、类别出度和 transition-out cache。

    held-out fold 的 query 不会进入 meta-training 的 allowed_groups，因而
    不需要也不会通过 LOO 统计泄漏到 held-out 评估。
    """
    row = train_df.iloc[int(sid)]
    stats = dict(full)
    if int(row.query_pseudo_session_trajectory_id) not in allowed_groups:
        return stats
    delta = {key: {} for key in ["poi_freq", "user_poi", "user_cat", "time_freq", "weekday_freq", "trans", "cat_trans", "out_cat_count"]}

    def dec(name, key):
        delta[name][key] = full[name].get(key, 0) - 1

    poi, user = int(row.PoiId), int(row.UserId)
    cat = int(row.PoiCategoryId) if pd.notna(row.PoiCategoryId) else -1
    meta = sample_df.set_index("check_ins_id").loc[row.check_ins_id]
    slot = int(meta.UTCTimeOffsetHour) if pd.notna(meta.UTCTimeOffsetHour) else -1
    weekday = int(meta.UTCTimeOffsetWeekday) if pd.notna(meta.UTCTimeOffsetWeekday) else -1
    for name, key in [("poi_freq", poi), ("user_poi", (user, poi)), ("user_cat", (user, cat)), ("time_freq", (slot, poi)), ("weekday_freq", (weekday, poi))]:
        dec(name, key)
    pos = source_pos.get(int(sid), -1)
    if pos >= 0:
        _, group, current_poi, _, current_cat, _, _ = source[pos]
        if pos > 0 and source[pos - 1][1] == group:
            prev = source[pos - 1]
            delta["trans"][(prev[2], current_poi)] = full["trans"].get((prev[2], current_poi), 0) - 1
            delta["cat_trans"][(prev[4], current_cat)] = full["cat_trans"].get((prev[4], current_cat), 0) - 1
            delta["out_cat_count"][prev[4]] = full["out_cat_count"].get(prev[4], 0) - 1
        if pos + 1 < len(source) and source[pos + 1][1] == group:
            nxt = source[pos + 1]
            delta["trans"][(current_poi, nxt[2])] = full["trans"].get((current_poi, nxt[2]), 0) - 1
            delta["cat_trans"][(current_cat, nxt[4])] = full["cat_trans"].get((current_cat, nxt[4]), 0) - 1
            delta["out_cat_count"][current_cat] = full["out_cat_count"].get(current_cat, 0) - 1
        if pos > 0 and pos + 1 < len(source) and source[pos - 1][1] == group and source[pos + 1][1] == group:
            prev, nxt = source[pos - 1], source[pos + 1]
            delta["trans"][(prev[2], nxt[2])] = full["trans"].get((prev[2], nxt[2]), 0) + 1
            delta["cat_trans"][(prev[4], nxt[4])] = full["cat_trans"].get((prev[4], nxt[4]), 0) + 1
            delta["out_cat_count"][prev[4]] = full["out_cat_count"].get(prev[4], 0) + 1
    for name in delta:
        stats[name] = OverlayCounter(full[name], delta[name])
    base_cache = full.get("trans_out_cache")
    if base_cache is None:
        base_cache = Counter()
        for (source_poi, _), value in full["trans"].items():
            base_cache[source_poi] += value
    cache_delta = Counter()
    for key, new_value in delta["trans"].items():
        cache_delta[key[0]] += int(new_value) - int(full["trans"].get(key, 0))
    cache_final = {key: int(base_cache.get(key, 0)) + int(value) for key, value in cache_delta.items()}
    stats["trans_out_cache"] = OverlayCounter(base_cache, cache_final)
    stats["stats_rows"] = int(full["stats_rows"]) - 1
    return stats
