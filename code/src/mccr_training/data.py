from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import PaperConfig


MAIN5 = ("melbourne", "sydney", "palembang", "tokyo", "tangerang")
ALL_CITIES = MAIN5 + ("nyc",)


@dataclass
class CityAsset:
    """一个城市的只读输入资产。

    `probabilities` 的第一维严格对应配置中的五个 teacher seed，第二维
    对应 canonical assignment 排序后的 query，第三维是完整 POI 概率向量。
    这里仅加载已有 CSV/NPZ/PT；clean implementation 不生成 teacher 预测。
    """
    city: str
    data_dir: Path
    oof_dir: Path
    assignment_path: Path
    assignment: pd.DataFrame
    train: pd.DataFrame
    sample: pd.DataFrame
    probabilities: np.ndarray


def canonical_city(city: str) -> str:
    value = city.lower().replace("foursquare-", "")
    return "nyc" if value in {"nyc", "foursquare_nyc"} else value


def city_paths(cfg: PaperConfig, city: str) -> tuple[Path, Path, Path]:
    """按照当前项目的 Main5/NYC 目录约定解析三个输入位置。"""
    city = canonical_city(city)
    if city in MAIN5:
        name = city.capitalize()
        data_dir = cfg.path_from_root("data_root") / "Main5" / name
        oof_dir = cfg.path_from_root("oof_root") / name
        assignment = oof_dir / "OOF_CANONICAL_ASSIGNMENT.csv"
    else:
        data_dir = cfg.path_from_root("data_root") / "Foursquare_NYC"
        oof_dir = cfg.path_from_root("oof_root") / "Foursquare_NYC"
        assignment = oof_dir / "NYC_OOF_CANONICAL_ASSIGNMENT.csv"
    return data_dir, oof_dir, assignment


def _sorted_by_ids(ids: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(ids.astype(np.int64), kind="stable")
    return ids[order], values[order]


def load_oof_seed(oof_dir: Path, seed: int, assignment: pd.DataFrame) -> np.ndarray:
    """读取单个 teacher seed 的 OOF 概率并按 sample_id 对齐。

    当前资产有两种合法形态：

    1. `seed*_terminal_oof_predictions.npz`，一个文件包含全部 terminal OOF；
    2. 每个 fold 下的 `prediction_detail.npz` 或 `heldout_predictions.npz`。

    两种形态都只允许通过 sample_id 对齐，禁止按文件遍历顺序猜测样本顺序。
    这一步只做读取和一致性检查，不会覆盖或重写 OOF 文件。
    """
    wanted = assignment["sample_id"].to_numpy(np.int64)
    terminal = oof_dir / f"seed{seed}" / f"seed{seed}_terminal_oof_predictions.npz"
    if terminal.exists():
        z = np.load(terminal, allow_pickle=False)
        ids, probs = _sorted_by_ids(z["sample_id"], np.asarray(z["probabilities"], dtype=np.float64))
        if not np.array_equal(ids, wanted):
            raise ValueError(f"OOF sample_id alignment failed: {terminal}")
        return probs

    if len(np.unique(wanted)) != len(wanted):
        raise ValueError("Duplicate OOF canonical sample_id")
    seen = np.zeros(len(wanted), dtype=bool)
    out: np.ndarray | None = None
    for folder in sorted((oof_dir / f"seed{seed}").glob("fold*")):
        for filename in ("prediction_detail.npz", "heldout_predictions.npz"):
            path = folder / filename
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=False)
            ids = z["sample_id"].astype(np.int64)
            probs = np.asarray(z["probabilities"], dtype=np.float64)
            if out is None:
                out = np.zeros((len(wanted), probs.shape[1]), dtype=np.float64)
            positions = np.searchsorted(wanted, ids)
            if np.any(positions >= len(wanted)) or not np.array_equal(wanted[positions], ids):
                raise ValueError(f"fold OOF sample_id alignment failed: {path}")
            if len(np.unique(positions)) != len(positions) or np.any(seen[positions]):
                raise ValueError(f"Duplicate OOF heldout identity: {path}")
            if not np.isfinite(probs).all():
                raise ValueError(f"Non-finite OOF probabilities: {path}")
            out[positions] = probs
            seen[positions] = True
    if out is None:
        raise FileNotFoundError(f"no OOF prediction for seed={seed}: {oof_dir}")
    if not seen.all():
        raise ValueError(f"Incomplete OOF coverage: {int(seen.sum())}/{len(wanted)}")
    return out


def load_city_asset(cfg: PaperConfig, city: str) -> CityAsset:
    """加载一个城市的 train、sample、canonical assignment 和全部 OOF seed。"""
    city = canonical_city(city)
    data_dir, oof_dir, assignment_path = city_paths(cfg, city)
    assignment = pd.read_csv(assignment_path).sort_values("sample_id").reset_index(drop=True)
    train = pd.read_csv(data_dir / "train_sample.csv")
    sample = pd.read_csv(data_dir / "sample.csv")
    probabilities = np.stack([load_oof_seed(oof_dir, seed, assignment) for seed in cfg.teacher_seeds])
    if probabilities.shape[1] != len(assignment):
        raise ValueError(f"OOF query count mismatch for {city}: {probabilities.shape}")
    return CityAsset(city, data_dir, oof_dir, assignment_path, assignment, train, sample, probabilities)


def load_test_probabilities(cfg: PaperConfig, city: str, seed: int) -> np.ndarray:
    """读取冻结 TEST 概率。

    Main5 与 NYC 的目录名、格式略有差异；代码按现有资产约定优先读取
    `test.pt`，否则读取 `test.npz`，并最终要求 sample id 恰为 0..N-1。
    TEST 标签只由调用方从 test_sample.csv 读取，绝不参与 scorer 训练。
    """
    city = canonical_city(city)
    if city in MAIN5:
        folder = cfg.path_from_root("test_root") / "main5" / city / "formal_e36" / f"seed{seed}"
    else:
        folder = cfg.path_from_root("test_root") / "external" / city / "formal_e36c" / f"seed{seed}"
    pt_path = folder / "test.pt"
    npz_path = folder / "test.npz"
    if pt_path.exists():
        obj = torch.load(pt_path, map_location="cpu", weights_only=False)
        ids = obj["sample_idx"].detach().cpu().numpy().astype(np.int64)
        probs = obj["probabilities"].detach().cpu().numpy().astype(np.float64)
    elif npz_path.exists():
        obj = np.load(npz_path, allow_pickle=False)
        ids = obj["sample_id"].astype(np.int64)
        probs = np.asarray(obj["probabilities"], dtype=np.float64)
    else:
        raise FileNotFoundError(f"no TEST prediction: {folder}")
    ids, probs = _sorted_by_ids(ids, probs)
    expected = np.arange(len(ids), dtype=np.int64)
    if not np.array_equal(ids, expected):
        raise ValueError(f"TEST sample alignment failed: {folder}")
    return probs


def load_frozen_hyperparameters(cfg: PaperConfig) -> dict[str, float]:
    """读取已经冻结的城市级 MLPDirect learning rate。"""
    path = cfg.path_from_root("hyperparameters")
    frame = pd.read_csv(path)
    return {str(row.city): float(row.MLPDirect_lr) for row in frame.itertuples(index=False)}


def load_freeze_manifest(cfg: PaperConfig) -> dict:
    """Research implementation."""
    return json.loads(cfg.path_from_root("freeze_manifest").read_text(encoding="utf-8"))
