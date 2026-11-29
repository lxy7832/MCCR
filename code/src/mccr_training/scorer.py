from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .reproducibility import seed_everything
from poi_core.scorer import FittedScorer, MLPDirect, pad_rows, score_rows






def _device() -> torch.device:
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")




def fit_mlp(rows: list[np.ndarray], candidates: list[np.ndarray], labels: np.ndarray, learning_rate: float, ranker_seed: int, epochs: int, weight_decay: float, effective_seed: int | None = None) -> FittedScorer:
    """按当前正式协议拟合 MLPDirect。

    只有 target 出现在候选列表中的 query 才进入训练；StandardScaler 只在
    这些 covered TRAIN candidate rows 上拟合。训练是全量 candidate-list
    batch、80 个 epoch、Adam、weight_decay=1e-4，loss 是候选位置上的
    listwise cross entropy，没有 dropout、scheduler 或 early stopping。
    """
    usable = [i for i, candidate in enumerate(candidates) if np.any(candidate == labels[i])]
    if not usable:
        raise RuntimeError("no target-covered training queries")
    scaler = StandardScaler().fit(np.vstack([rows[i] for i in usable]))
    x, mask = pad_rows([rows[i] for i in usable], scaler)
    target_position = np.asarray([int(np.flatnonzero(candidates[i] == labels[i])[0]) for i in usable], dtype=np.int64)
    seed_everything(int(ranker_seed) + 1 if effective_seed is None else int(effective_seed))
    device = _device()
    model = MLPDirect(x.shape[-1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    xt = torch.as_tensor(x, device=device)
    mt = torch.as_tensor(mask, device=device)
    yt = torch.as_tensor(target_position, device=device)
    row_index = torch.arange(len(target_position), device=device)
    for _ in range(int(epochs)):
        model.train()
        scores = model(xt).masked_fill(~mt, -1e9)
        loss = (-F.log_softmax(scores, dim=1)[row_index, yt]).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return FittedScorer(model.eval(), scaler, device, "MLPDirect")


def fit_linear(rows, candidates, labels, learning_rate, ranker_seed, epochs, weight_decay) -> FittedScorer:
    """论文对照用 LinearDirect，训练流程保持 scorer-side 旧协议。"""
    usable = [i for i, candidate in enumerate(candidates) if np.any(candidate == labels[i])]
    scaler = StandardScaler().fit(np.vstack([rows[i] for i in usable]))
    x, mask = pad_rows([rows[i] for i in usable], scaler)
    target_position = np.asarray([int(np.flatnonzero(candidates[i] == labels[i])[0]) for i in usable], dtype=np.int64)
    seed_everything(int(ranker_seed))
    device = _device()
    model = nn.Linear(x.shape[-1], 1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    xt = torch.as_tensor(x, device=device); mt = torch.as_tensor(mask, device=device); yt = torch.as_tensor(target_position, device=device)
    row_index = torch.arange(len(target_position), device=device)
    for _ in range(int(epochs)):
        # nn.Linear 对三维候选张量返回 [batch, candidate, 1]，而 mask
        # 是 [batch, candidate]。必须先去掉最后的单通道维度，才能执行
        # candidate-level masked log-softmax；这与 MLPDirect 的 forward
        # 已经 squeeze(-1) 的行为保持一致，也避免广播产生错误维度。
        scores = model(xt).squeeze(-1).masked_fill(~mt, -1e9)
        loss = (-F.log_softmax(scores, dim=1)[row_index, yt]).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    return FittedScorer(model.eval(), scaler, device, "LinearDirect")


def fit_logistic(rows, candidates, labels, c_value: float) -> FittedScorer:
    """论文对照用 pointwise LogisticRegression；不作为正式 MLPDirect 主线。"""
    usable = [i for i, candidate in enumerate(candidates) if np.any(candidate == labels[i])]
    scaler = StandardScaler().fit(np.vstack([rows[i] for i in usable]))
    x = np.vstack([scaler.transform(rows[i]) for i in usable])
    y = np.concatenate([np.asarray([int(candidate == labels[i]) for candidate in candidates[i]], dtype=np.int64) for i in usable])
    model = LogisticRegression(C=float(c_value), max_iter=2000, class_weight=None, random_state=42)
    model.fit(x, y)
    return FittedScorer(model, scaler, _device(), "LogisticPointwise")


