from __future__ import annotations

import numpy as np


def rerank_candidates(base_probabilities: np.ndarray, candidates: list[np.ndarray] | np.ndarray, scores: np.ndarray) -> np.ndarray:
    """复制正式重排序规则。

    先对完整 POI 概率做稳定降序排序；然后只用 scorer 分数改写前 K 个
    candidate 位置。K 之外的 POI 以及它们之间的相对顺序完全保留。scorer
    分数相等时同样使用稳定排序，因此不会引入额外的随机 tie-breaking。
    """
    base_order = np.argsort(-base_probabilities, axis=1, kind="stable")
    output = base_order.copy()
    for index, candidate in enumerate(candidates):
        length = len(candidate)
        order = np.argsort(-scores[index, :length], kind="stable")
        output[index, :length] = np.asarray(candidate)[order]
    return output
