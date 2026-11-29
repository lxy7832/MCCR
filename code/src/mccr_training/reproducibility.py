from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int, threads: int = 3) -> None:
    """复制正式 scorer 的随机性设置。

    正式 MLPDirect 在每次拟合前使用 `ranker_seed + 1`，同时设置 Python、
    NumPy、PyTorch 和 CUDA 随机种子，并固定 PyTorch 线程数。这里不改变
    teacher 的 seed，也不启动任何 STHGCN 训练；它只控制 candidate scorer。
    """
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.set_num_threads(int(threads))
