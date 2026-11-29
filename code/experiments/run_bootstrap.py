from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mccr_training.config import load_config
from mccr_training.data import ALL_CITIES, load_test_probabilities
from mccr_training.metrics import per_query_metrics


def main() -> None:
    """对已有 clean ranking 做 query-level paired bootstrap。

    bootstrap 只读取 clean 输出和冻结 TEST 概率；不会重新训练 scorer，也
    不会写回旧项目的 bootstrap 结果。
    """
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=None); parser.add_argument("--replicates", type=int, default=10000); parser.add_argument("--seed", type=int, default=20260830); parser.add_argument("--output-root", type=Path, default=None); args = parser.parse_args()
    cfg = load_config(args.config); root = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "main" / "rank_orders"; rows = []
    for city in ALL_CITIES:
        test = pd.read_csv((cfg.path_from_root("data_root") / ("Foursquare_NYC" if city == "nyc" else f"Main5/{city.capitalize()}")) / "test_sample.csv"); labels = test.PoiId.astype(int).to_numpy()
        for baseline in ("BaseOnly",):
            for seed in cfg.teacher_seeds:
                clean_path = root / f"{city}_seed{seed}_MLPDirect_K{cfg.k}.npy"
                if not clean_path.exists(): continue
                clean = np.load(clean_path); prob = load_test_probabilities(cfg, city, seed); base = np.argsort(-prob, axis=1, kind="stable")
                for metric in ("Recall@1", "Recall@5", "Recall@10", "Recall@20", "NDCG@5", "MRR"):
                    delta = per_query_metrics(clean, labels)[metric] - per_query_metrics(base, labels)[metric]
                    rng = np.random.default_rng(args.seed + sum(map(ord, city)) + seed + len(metric)); sample_means = np.asarray([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(args.replicates)])
                    rows.append({"city": city, "seed": seed, "comparison": f"MLPDirect(K{cfg.k})-{baseline}", "metric": metric, "observed_delta": float(delta.mean()), "bootstrap_mean": float(sample_means.mean()), "ci2.5": float(np.quantile(sample_means, .025)), "ci97.5": float(np.quantile(sample_means, .975)), "n_boot": args.replicates, "bootstrap_seed": args.seed})
    if not rows:
        raise RuntimeError("No ranking inputs were evaluated")
    out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "bootstrap"; out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "K20_PAIRED_BOOTSTRAP.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
