from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import argparse
from pathlib import Path

import pandas as pd

from mccr_training.config import load_config
from mccr_training.data import ALL_CITIES, load_test_probabilities
from mccr_training.evaluation import build_loo_cache, prepare_asset, test_rows, train_rows, load_city_learning_rates, select_context
from mccr_training.metrics import metrics_from_order
from mccr_training.rerank import rerank_candidates
from mccr_training.scorer import fit_mlp, score_rows


def main() -> None:
    """运行 BaseScoreOnly、ContextOnly、FullContext 三个输入分支。

    三个分支共享相同的冻结 teacher、candidate、LOO/context 和训练协议，
    唯一变化是送入 scorer 的输入列：1、15 或 16 维。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--city", action="append", choices=list(ALL_CITIES), default=None)
    parser.add_argument("--output-root", type=Path, default=None); args = parser.parse_args()
    cfg = load_config(args.config); cities = args.city or list(ALL_CITIES); rows_out = []
    out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "input_ablation"
    for city in cities:
        prepared = prepare_asset(cfg, city); loo = build_loo_cache(prepared, progress=True); lrs = load_city_learning_rates(cfg)
        for seed in cfg.teacher_seeds:
            tr, tc, yl = train_rows(prepared, cfg, seed, cfg.k, loo)
            prob, te, ce, labels = test_rows(prepared, cfg, seed, cfg.k)
            branches = {"BaseScoreOnly": (lambda x: x[:, :1]), "ContextOnly": (lambda x: x[:, 1:]), "FullContext": (lambda x: x)}
            for branch, selector in branches.items():
                train_rows_branch = [selector(row) for row in tr]; test_rows_branch = [selector(row) for row in te]
                model = fit_mlp(train_rows_branch, tc, yl, lrs[city], cfg.ranker_seed, cfg.epochs, cfg.weight_decay)
                scores = score_rows(model, test_rows_branch); order = rerank_candidates(prob, ce, scores)
                rows_out.append({"city": city, "seed": seed, "branch": branch, "K": cfg.k, "input_dim": train_rows_branch[0].shape[1], **metrics_from_order(order, labels)})
    out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows_out).to_csv(out / "K20_INPUT_ABLATION_SEED_CITY.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
