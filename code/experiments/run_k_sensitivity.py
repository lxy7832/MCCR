from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import argparse
from pathlib import Path

import pandas as pd

from mccr_training.config import load_config
from mccr_training.data import MAIN5
from mccr_training.evaluation import build_loo_cache, prepare_asset, test_rows, train_rows, load_city_learning_rates
from mccr_training.metrics import metrics_from_order
from mccr_training.rerank import rerank_candidates
from mccr_training.scorer import fit_mlp, score_rows


def main() -> None:
    """在显式给定的 K 列表上做候选宽度描述性敏感性分析。

    该脚本不修改 paper_k20.yaml 的正式 K；K=20 主实验仍只从配置读取。
    """
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=None); parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 7, 10, 15, 20]); parser.add_argument("--output-root", type=Path, default=None); parser.add_argument("--city", action="append", choices=list(MAIN5), default=None); args = parser.parse_args()
    cfg = load_config(args.config); rows = []; out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "k_sensitivity"; lrs = load_city_learning_rates(cfg)
    for city in args.city or MAIN5:
        prepared = prepare_asset(cfg, city); loo = build_loo_cache(prepared, progress=True)
        for seed in cfg.teacher_seeds:
            for k in args.k:
                tr, tc, yl = train_rows(prepared, cfg, seed, k, loo); prob, te, ce, labels = test_rows(prepared, cfg, seed, k)
                model = fit_mlp(tr, tc, yl, lrs[city], cfg.ranker_seed, cfg.epochs, cfg.weight_decay)
                order = rerank_candidates(prob, ce, score_rows(model, te)); covered = [int(label in candidate) for label, candidate in zip(labels, ce)]
                rows.append({"status": "POST_SELECTION_CHARACTERIZATION", "city": city, "seed": seed, "K": k, "coverage": sum(covered) / len(covered), "mean_candidate_size": sum(map(len, ce)) / len(ce), **metrics_from_order(order, labels)})
    out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "MLP_K_SEED_CITY.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
