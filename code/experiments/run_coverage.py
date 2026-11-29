from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

import argparse
from pathlib import Path

import pandas as pd

from mccr_training.config import load_config
from mccr_training.data import ALL_CITIES, load_test_probabilities
from mccr_training.evaluation import prepare_asset
from mccr_training.features import stable_topk


def main() -> None:
    """计算真实标签是否落入单 seed 的稳定 Top-K 候选集合。"""
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=None); parser.add_argument("--city", action="append", choices=list(ALL_CITIES), default=None); parser.add_argument("--output-root", type=Path, default=None); args = parser.parse_args()
    cfg = load_config(args.config); rows = []
    for city in args.city or list(ALL_CITIES):
        prepared = prepare_asset(cfg, city); test = pd.read_csv(prepared["asset"].data_dir / "test_sample.csv"); labels = test.PoiId.astype(int).to_numpy()
        for seed in cfg.teacher_seeds:
            prob = load_test_probabilities(cfg, city, seed); candidates = stable_topk(prob, cfg.k); covered = [int(y in c) for y, c in zip(labels, candidates)]
            rows.append({"city": city, "seed": seed, "K": cfg.k, "coverage": sum(covered) / len(covered), "covered_count": sum(covered), "sample_count": len(covered), "mean_candidate_size": sum(map(len, candidates)) / len(candidates)})
    out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "coverage"; out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "K20_COVERAGE_SEED_CITY.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
