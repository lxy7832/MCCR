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
from mccr_training.evaluation import run_city_seed
from mccr_training.metrics import metrics_from_order


def main() -> None:
    """比较基础完整排序与 clean reranked 排序的 Recovery/Damage。"""
    parser = argparse.ArgumentParser(); parser.add_argument("--config", type=Path, default=None); parser.add_argument("--city", action="append", choices=list(ALL_CITIES), default=None); parser.add_argument("--output-root", type=Path, default=None); args = parser.parse_args()
    cfg = load_config(args.config); rows = []; out = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "recovery_damage"; rank_dir = (args.output_root.resolve() if args.output_root else cfg.path.parent.parent.parent / "POI_Outputs") / "main" / "rank_orders"
    for city in args.city or list(ALL_CITIES):
        test = pd.read_csv((cfg.path_from_root("data_root") / ("Foursquare_NYC" if city == "nyc" else f"Main5/{city.capitalize()}")) / "test_sample.csv"); labels = test.PoiId.astype(int).to_numpy()
        for seed in cfg.teacher_seeds:
            prob = load_test_probabilities(cfg, city, seed); base = np.argsort(-prob, axis=1, kind="stable"); clean = np.load(rank_dir / f"{city}_seed{seed}_MLPDirect_K{cfg.k}.npy") if (rank_dir / f"{city}_seed{seed}_MLPDirect_K{cfg.k}.npy").exists() else None
            if clean is None: run_city_seed(cfg, city, seed, rank_dir); clean = np.load(rank_dir / f"{city}_seed{seed}_MLPDirect_K{cfg.k}.npy")
            base_correct = base[:, 0] == labels; clean_correct = clean[:, 0] == labels
            rows.append({"city": city, "seed": seed, "K": cfg.k, "Recovery": int(np.sum(~base_correct & clean_correct)), "Damage": int(np.sum(base_correct & ~clean_correct)), "Net_Recovery": int(np.sum(~base_correct & clean_correct) - np.sum(base_correct & ~clean_correct)), "Total": len(labels)})
    out.mkdir(parents=True, exist_ok=True); pd.DataFrame(rows).to_csv(out / "K20_RECOVERY_DAMAGE_SEED_CITY.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__": main()
