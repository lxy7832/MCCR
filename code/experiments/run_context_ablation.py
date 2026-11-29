from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mccr_training.config import load_config
from mccr_training.data import ALL_CITIES
from mccr_training.evaluation import CONTEXT_GROUPS, build_loo_cache, prepare_asset, select_context, test_rows, train_rows, load_city_learning_rates
from mccr_training.metrics import metrics_from_order
from mccr_training.rerank import rerank_candidates
from mccr_training.scorer import fit_mlp, score_rows


def main() -> None:
    """逐组删除 Context15 特征，保持 base log score 和其余流程不变。"""
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=None); parser.add_argument("--city", action="append", choices=list(ALL_CITIES), default=None); parser.add_argument("--output-root", type=Path, default=None); args = parser.parse_args()
    cfg = load_config(args.config); rows_out = []; cities = args.city or list(ALL_CITIES); out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "context_ablation"
    branches = ["FullContext"] + [f"w/o {name}" for name in CONTEXT_GROUPS]
    for city in cities:
        prepared = prepare_asset(cfg, city); loo = build_loo_cache(prepared, progress=True); lrs = load_city_learning_rates(cfg)
        for seed in cfg.teacher_seeds:
            tr, tc, yl = train_rows(prepared, cfg, seed, cfg.k, loo); prob, te, ce, labels = test_rows(prepared, cfg, seed, cfg.k)
            for branch in branches:
                # 每个消融分支仍保留第 0 列 base log probability；只删除
                # 指定 Context group 的列，不能重新计算或重排剩余列。
                train_branch = [np.concatenate([row[:, :1], select_context(row[:, 1:], branch)], axis=1) for row in tr]
                test_branch = [np.concatenate([row[:, :1], select_context(row[:, 1:], branch)], axis=1) for row in te]
                model = fit_mlp(train_branch, tc, yl, lrs[city], cfg.ranker_seed, cfg.epochs, cfg.weight_decay)
                order = rerank_candidates(prob, ce, score_rows(model, test_branch))
                rows_out.append({"city": city, "seed": seed, "branch": branch, "K": cfg.k, "input_dim": train_branch[0].shape[1], **metrics_from_order(order, labels)})
    out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows_out).to_csv(out / "K20_CONTEXT_ABLATION_SEED_CITY.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
