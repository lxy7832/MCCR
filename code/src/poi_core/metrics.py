from __future__ import annotations

import math

import numpy as np


METRICS = ("Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@5", "MRR")


def metrics_from_order(order: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """按完整 POI ranking 计算论文使用的六个指标。

    Recall@k 使用真实 POI 的完整 ranking 位置；NDCG@5 使用单个相关项
    `1/log2(rank+1)`；MRR 使用 `1/rank`。这与 candidate coverage 无关，
    因为 candidate 之外的 POI 仍保留在完整 ranking 中。
    """
    inverse = np.empty_like(order, dtype=np.int32)
    inverse[np.arange(len(labels))[:, None], order] = np.arange(order.shape[1])[None, :]
    rank = inverse[np.arange(len(labels)), labels] + 1
    return {
        "Recall@1": float(np.mean(rank <= 1)),
        "Recall@5": float(np.mean(rank <= 5)),
        "Recall@10": float(np.mean(rank <= 10)),
        "Recall@20": float(np.mean(rank <= 20)),
        "NDCG@5": float(np.mean(np.where(rank <= 5, 1.0 / np.log2(rank + 1.0), 0.0))),
        "MRR": float(np.mean(1.0 / rank)),
    }


def per_query_metrics(order: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """返回 query 级指标，供 paired bootstrap 使用。"""
    inverse = np.empty_like(order, dtype=np.int32)
    inverse[np.arange(len(labels))[:, None], order] = np.arange(order.shape[1])[None, :]
    rank = inverse[np.arange(len(labels)), labels] + 1
    return {
        "Recall@1": (rank <= 1).astype(float),
        "Recall@5": (rank <= 5).astype(float),
        "Recall@10": (rank <= 10).astype(float),
        "Recall@20": (rank <= 20).astype(float),
        "NDCG@5": np.where(rank <= 5, 1.0 / np.log2(rank + 1.0), 0.0),
        "MRR": 1.0 / rank,
    }
