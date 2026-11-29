from __future__ import annotations

import numpy as np

from .context import compact_context


def stable_topk(probabilities: np.ndarray, k: int) -> np.ndarray:
    """取同一个冻结 teacher 概率向量的稳定降序 Top-K。

    `kind="stable"` 是旧代码的 tie handling：概率相同时保留 POI 原始列顺序。
    K 由调用方从正式配置传入；主路线唯一使用 K=20，K sensitivity 另行
    显式传入候选宽度。
    """
    return np.argsort(-probabilities, axis=1, kind="stable")[:, : int(k)].astype(np.int64)


def candidate_representation(base_probabilities: np.ndarray, candidates: np.ndarray, context_features: np.ndarray) -> np.ndarray:
    """拼接正式 16 维 candidate representation。

    第 0 列是候选自己的 `log(max(P_base,1e-12))`，后 15 列严格来自
    Context15。这里保留的是 log probability，不是原始 probability。
    """
    base_log = np.log(np.maximum(base_probabilities[candidates], 1e-12))[:, None]
    return np.concatenate([base_log, context_features], axis=1)


def context_representation(candidates: np.ndarray, context: dict, stats: dict) -> np.ndarray:
    return compact_context(candidates, context, stats)


def build_rows(probabilities: np.ndarray, candidate_rows: np.ndarray, contexts: list[dict], stats: dict, ids: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """为一批 query 生成候选表示；函数只负责表示，不负责训练和重排序。"""
    rows, candidates = [], []
    for index, sid in enumerate(ids.astype(int)):
        candidate = candidate_rows[index]
        context_features = context_representation(candidate, contexts[int(sid)], stats)
        rows.append(candidate_representation(probabilities[index], candidate, context_features))
        candidates.append(candidate)
    return rows, candidates
