from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import PaperConfig
from .context import build_query_context
from .data import ALL_CITIES, CityAsset, load_city_asset, load_test_probabilities
from .features import stable_topk, candidate_representation, context_representation
from .loo import build_train_stats, make_loo_stats_fast, prepare_source, with_transition_cache
from .metrics import metrics_from_order
from .rerank import rerank_candidates
from .scorer import FittedScorer, fit_linear, fit_logistic, fit_mlp, score_rows


CONTEXT_GROUPS = {
    "FrequencyTime": (0, 8, 9),
    "RecentTransition": (1, 2, 3, 4),
    "UserPreference": (6, 7),
    "Spatial": (10, 11, 12),
    "Category": (5, 13, 14),
}


def prepare_asset(cfg: PaperConfig, city: str) -> dict:
    """Research implementation."""
    asset = load_city_asset(cfg, city)
    if asset.probabilities.ndim != 3:
        raise ValueError(
            f"expected [teacher_seed, query, poi] OOF probabilities, got "
            f"shape={asset.probabilities.shape} for {asset.city}"
        )
    # 论文定义 N_p=|V|。这里显式从 frozen OOF teacher 的完整输出空间
    # 读取宽度；OOF 概率与 TEST 概率都必须在同一个 POI 空间中，不能再

    base_probability_width = int(asset.probabilities.shape[2])
    groups = set(asset.assignment.trajectory_id.astype(int).tolist())
    stats = with_transition_cache(build_train_stats(asset.train, asset.sample, groups, base_probability_width))
    if int(stats["num_poi"]) != base_probability_width:
        raise AssertionError(
            f"N_p mismatch for {asset.city}: stats={stats['num_poi']} "
            f"vs frozen OOF width={base_probability_width}"
        )
    source = prepare_source(asset.train, asset.sample, groups)
    context_builder = build_query_context
    contexts = context_builder(asset.train, asset.sample, asset.assignment.sample_id.to_numpy(np.int64), city=asset.city)
    context_by_sid = {int(sid): contexts[int(sid)] for sid in asset.assignment.sample_id.astype(int)}
    if any(value is None for value in context_by_sid.values()):
        raise RuntimeError(f"missing causal TRAIN context for {city}")
    return {
        "asset": asset,
        "groups": groups,
        "stats": stats,
        "num_poi": base_probability_width,
        "base_probability_width": base_probability_width,
        "source": source,
        "source_pos": {int(row[0]): i for i, row in enumerate(source)},
        "context_by_sid": context_by_sid,
    }


def build_loo_cache(prepared: dict, progress: bool = False) -> dict[int, dict]:
    """为每个正式 TRAIN query 预计算一份自身排除后的统计 overlay。"""
    asset: CityAsset = prepared["asset"]
    loo = {}
    for number, sid in enumerate(asset.assignment.sample_id.astype(int), 1):
        loo[int(sid)] = make_loo_stats_fast(asset.train, asset.sample, prepared["groups"], int(sid), prepared["stats"], prepared["source"], prepared["source_pos"])
        if progress and number % 1000 == 0:
            print(f"LOO city={asset.city} rows={number}/{len(asset.assignment)}", flush=True)
    return loo


def train_rows(prepared: dict, cfg: PaperConfig, seed: int, k: int | None = None, loo: dict[int, dict] | None = None, context_branch: str = "FullContext"):
    """生成单 teacher seed 的 TRAIN candidate rows。

    每个 seed 独立使用自己的冻结 OOF 概率和稳定 Top-K；不会把五个 teacher
    的概率平均后再训练 MLPDirect。LOO 只用于 TRAIN scorer 输入统计。
    """
    k = cfg.k if k is None else int(k)
    asset: CityAsset = prepared["asset"]
    seed_index = cfg.teacher_seeds.index(int(seed))
    probabilities = asset.probabilities[seed_index]
    if int(probabilities.shape[1]) != int(prepared["num_poi"]):
        raise AssertionError(
            f"TRAIN frozen probability width mismatch for {asset.city} seed={seed}: "
            f"{probabilities.shape[1]} != N_p={prepared['num_poi']}"
        )
    candidates = stable_topk(probabilities, k)
    contexts = prepared["context_by_sid"]
    labels = asset.assignment.label.to_numpy(np.int64)
    rows, candidate_rows = [], []
    loo = loo or {}
    for index, sid0 in enumerate(asset.assignment.sample_id.astype(int)):
        sid = int(sid0)
        stats = loo[sid] if loo else prepared["stats"]
        context_features = context_representation(candidates[index], contexts[sid], stats)
        context_features = select_context(context_features, context_branch)
        rows.append(candidate_representation(probabilities[index], candidates[index], context_features))
        candidate_rows.append(candidates[index])
    return rows, candidate_rows, labels


def test_rows(prepared: dict, cfg: PaperConfig, seed: int, k: int | None = None, context_branch: str = "FullContext"):
    """生成单 teacher seed 的 TEST candidate rows。

    TEST context/statistics 只使用完整 TRAIN 统计，读取冻结 TEST 概率；
    TEST 标签仅用于最后 metrics，不进入 context、scaler 或 scorer fit。
    """
    k = cfg.k if k is None else int(k)
    asset: CityAsset = prepared["asset"]
    test_df = pd.read_csv(asset.data_dir / "test_sample.csv")
    probabilities = load_test_probabilities(cfg, asset.city, seed)
    # 这是 N_p=|V| 的第二个入口断言：TRAIN OOF 与冻结 TEST 必须共享
    # 完整 POI 输出空间。若宽度不同，继续构造 context 会把平滑统计与
    # teacher 列索引错配，因此宁可立即失败也不静默截断或补零。
    if int(probabilities.shape[1]) != int(prepared["num_poi"]):
        raise AssertionError(
            f"TEST frozen probability width mismatch for {asset.city} seed={seed}: "
            f"{probabilities.shape[1]} != N_p={prepared['num_poi']}"
        )
    contexts = build_query_context(test_df, asset.sample, np.arange(len(test_df), dtype=int), city=asset.city)
    candidates = stable_topk(probabilities, k)
    rows, candidate_rows = [], []
    for index, candidate in enumerate(candidates):
        if contexts[index] is None:
            raise RuntimeError(f"missing causal TEST context city={asset.city} sample_id={index}")
        context_features = select_context(context_representation(candidate, contexts[index], prepared["stats"]), context_branch)
        rows.append(candidate_representation(probabilities[index], candidate, context_features))
        candidate_rows.append(candidate)
    labels = test_df.PoiId.astype(int).to_numpy()
    return probabilities, rows, candidate_rows, labels


def select_context(values: np.ndarray, branch: str) -> np.ndarray:
    """按论文消融组删除 Context 列，保留 base score 列由调用方拼接。"""
    if branch == "FullContext":
        return values
    group = branch.replace("w/o ", "")
    keep = [index for index in range(values.shape[1]) if index not in CONTEXT_GROUPS[group]]
    return values[:, keep]


def fit_branch(rows, candidates, labels, cfg: PaperConfig, city: str, branch: str = "MLPDirect") -> FittedScorer:
    """根据正式城市冻结 learning rate 拟合 scorer。"""
    lr = load_city_learning_rates(cfg)[city]
    if branch == "MLPDirect":
        return fit_mlp(rows, candidates, labels, lr, cfg.ranker_seed, cfg.epochs, cfg.weight_decay)
    if branch == "LinearDirect":
        return fit_linear(rows, candidates, labels, lr, cfg.ranker_seed, cfg.epochs, cfg.weight_decay)
    raise ValueError(f"unsupported branch: {branch}")


def load_city_learning_rates(cfg: PaperConfig) -> dict[str, float]:
    frame = pd.read_csv(cfg.path_from_root("hyperparameters"))
    return {str(row.city): float(row.MLPDirect_lr) for row in frame.itertuples(index=False)}


def run_prepared_city_seed(cfg: PaperConfig, prepared: dict, loo: dict[int, dict], seed: int, output_dir: Path | None = None) -> dict:
    """在已准备好的城市资产上执行一个 teacher-seed 分支。

    一个城市的 TRAIN/OOF 资产和 LOO cache 与 teacher seed 无关，因此主入口
    会按城市复用它们；只有概率向量、candidate rows 和 scorer fit 随 seed
    改变。这样既保持结果语义，又避免五次重复构造大型统计对象。
    """
    city = prepared["asset"].city
    train_x, train_candidates, train_labels = train_rows(prepared, cfg, seed, cfg.k, loo)
    scorer = fit_branch(train_x, train_candidates, train_labels, cfg, city, "MLPDirect")
    probabilities, test_x, test_candidates, labels = test_rows(prepared, cfg, seed, cfg.k)
    candidate_scores = score_rows(scorer, test_x)
    order = rerank_candidates(probabilities, test_candidates, candidate_scores)
    result = {"city": city, "seed": int(seed), "K": cfg.k, "n_test": len(labels), **metrics_from_order(order, labels)}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir / f"{city}_seed{seed}_MLPDirect_K{cfg.k}.npy", order)
    return result


def run_city_seed(cfg: PaperConfig, city: str, seed: int, output_dir: Path | None = None, progress: bool = False) -> dict:
    """执行一个 city × teacher-seed 的 clean MLPDirect K=20 分支。"""
    prepared = prepare_asset(cfg, city)
    loo = build_loo_cache(prepared, progress=progress)
    return run_prepared_city_seed(cfg, prepared, loo, seed, output_dir)


def base_order_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return metrics_from_order(np.argsort(-probabilities, axis=1, kind="stable"), labels)
