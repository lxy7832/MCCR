"""Compute the six formal metrics from newly generated target ranks."""
import argparse
import json
import pathlib
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True, type=pathlib.Path)
    parser.add_argument('--output', required=True, type=pathlib.Path)
    args = parser.parse_args()
    with np.load(args.predictions, allow_pickle=False) as data:
        ranks = np.asarray(data['target_rank'], dtype=np.float64)
    if ranks.ndim != 1 or not len(ranks) or not np.isfinite(ranks).all() or (ranks < 1).any():
        raise ValueError('target_rank must contain positive finite ranks')
    metrics = {'Recall@' + str(k): float(np.mean(ranks <= k)) for k in [1, 5, 10, 20]}
    metrics['NDCG@5'] = float(np.mean(np.where(ranks <= 5, 1 / np.log2(ranks + 1), 0)))
    metrics['MRR'] = float(np.mean(1 / ranks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'n_test': len(ranks), 'metrics': metrics}, indent=2), encoding='utf-8')
    print(json.dumps(metrics))

if __name__ == '__main__':
    main()
