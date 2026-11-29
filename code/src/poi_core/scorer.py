from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

@dataclass
class FittedScorer:
    """保存 scorer、训练期 StandardScaler、设备和方法名。"""
    model: object
    scaler: StandardScaler
    device: torch.device
    method: str

class MLPDirect(nn.Module):
    """正式 MLPDirect：input -> 64 -> 32 -> 1，两个 ReLU。"""
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)

def pad_rows(rows: list[np.ndarray], scaler: StandardScaler) -> tuple[np.ndarray, np.ndarray]:
    """将候选列表补齐成 batch，并用 mask 屏蔽不存在的候选位置。

    正式 K=20 时每行通常长度相同，但保留旧代码的通用 padding 语义，便于
    K sensitivity 和消融分支复用；padding 值不会参与 softmax。
    """
    scaled = [scaler.transform(row).astype(np.float32) for row in rows]
    max_candidates = max(len(row) for row in scaled)
    dimension = scaled[0].shape[1]
    values = np.zeros((len(scaled), max_candidates, dimension), dtype=np.float32)
    mask = np.zeros((len(scaled), max_candidates), dtype=bool)
    for index, row in enumerate(scaled):
        values[index, : len(row)] = row
        mask[index, : len(row)] = True
    return values, mask

def score_rows(fitted: FittedScorer, rows: list[np.ndarray]) -> np.ndarray:
    """只计算候选分数，不改变候选顺序；排序由 rerank.py 统一处理。"""
    if fitted.method == "LogisticPointwise":
        return np.asarray([fitted.model.decision_function(fitted.scaler.transform(row)) for row in rows], dtype=np.float64)
    x, _ = pad_rows(rows, fitted.scaler)
    with torch.no_grad():
        values = fitted.model(torch.as_tensor(x, device=fitted.device)).detach().cpu().numpy()
    if values.ndim == 3:
        values = values.squeeze(-1)
    return values[:, : max(len(row) for row in rows)]
