"""LSTPM Main5 original forward with configurable external data/weights."""
import argparse, json, pathlib, copy, random, sys
import numpy as np, torch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import safe_torch, safe_pickle, load_probs, sha
from poi_core.lstpm import LSTPM
from poi_core.batch import BatchPAD

def main(config_path=None, output_path=None, return_prediction=False):
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args() if config_path is None else argparse.Namespace(config=str(config_path), output=str(output_path))
    cp = pathlib.Path(args.config).resolve()
    cfg = json.loads(cp.read_text(encoding='utf-8-sig'))
    if cfg.get('evaluation_split', 'test') != 'test' and cfg['resources'].get('reference_prediction'):
        raise ValueError('Alternate split requires its own reference configuration')
    out = pathlib.Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def path(key):
        return (cp.parent / pathlib.Path(cfg['resources'][key])).resolve()
    for (k, h) in cfg['sha256'].items():
        assert sha(path(k)) == h, (k, 'SHA_MISMATCH')
    assert torch.cuda.is_available(), 'Do not silently replace historical GPU protocol'
    torch.set_num_threads(3)
    seed = int(cfg['seed'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = safe_pickle(path('data'))
    config = cfg['model_config'].copy()
    config['device'] = torch.device('cuda:0')
    payload = safe_torch(path('checkpoint'))
    state = payload[0] if isinstance(payload, (list, tuple)) else payload.get('model_state_dict', payload)
    model = LSTPM(config, data['feature']).cuda()
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    names = {'history_loc': 'array of int', 'history_tim': 'array of int', 'current_loc': 'int', 'current_tim': 'int', 'dilated_rnn_input_index': 'no_pad_int', 'history_avg_distance': 'no_pad_float', 'target': 'int', 'uid': 'int'}

    def collate(records):
        batch = BatchPAD(names, data['pad_item'], None)
        for q in records:
            batch.append(copy.deepcopy(q['trace']))
        batch.padding()
        batch.to_tensor(torch.device('cuda:0'))
        return (batch, [q['qid'] for q in records])
    split_name = cfg.get('evaluation_split', 'test')
    if split_name not in ('train', 'val', 'test'):
        raise ValueError('Unsupported evaluation split')
    records = data['records'][split_name]
    ids = np.asarray([q['qid'] for q in records])
    labels = np.asarray([q['trace'][6] for q in records])
    where = {int(q): i for (i, q) in enumerate(ids)}
    split_name = cfg.get('evaluation_split', 'test')
    rng_key = split_name + '_rng'
    rng = path(rng_key) if cfg['resources'].get(rng_key) else None
    loader = torch.utils.data.DataLoader(records, batch_size=20, shuffle=bool(rng), num_workers=0, collate_fn=collate)
    if rng:
        torch.set_rng_state(safe_torch(rng))
    ref = None
    sort = np.argsort(ids, kind='stable')
    if cfg['resources'].get('reference_prediction'):
        (ref, rids, ry) = load_probs(path('reference_prediction'))
        assert np.array_equal(ids[sort], rids)
        if ry is not None:
            assert np.array_equal(labels[sort], ry)
    output = np.empty((len(records), data['feature']['loc_size']), np.float32)
    with torch.inference_mode():
        for (b, qs) in loader:
            scores = model.predict(b).cpu().numpy()
            for (q, s) in zip(qs, scores):
                output[where[int(q)]] = s
    probs = np.exp(output).astype(np.float32)[sort]
    labels = labels[sort]
    ids = ids[sort]
    rank = np.argsort(-output[sort].astype(float), axis=1, kind='stable')
    oldrank = np.argsort(-ref.astype(float), axis=1, kind='stable') if ref is not None else None
    rr = np.argmax(rank == labels[:, None], axis=1) + 1
    np.savez_compressed(out / 'compact_predictions.npz', sample_id=ids, labels=labels, top20=rank[:, :20], target_rank=rr)
    result = dict(seed=seed, n_test=len(ids), strict_load=True, batch_size=20, num_workers=0, test_rng_restored=bool(rng), reference_probability_exact=(bool(np.array_equal(probs, ref)) if ref is not None else None), max_abs_probability_error=(float(np.max(np.abs(probs.astype(float) - ref.astype(float)))) if ref is not None else None), top1_equal=(int(np.sum(rank[:, 0] == oldrank[:, 0])) if ref is not None else None), top20_order_equal=(int(np.sum(np.all(rank[:, :20] == oldrank[:, :20], axis=1))) if ref is not None else None), checkpoint_sha256=sha(path('checkpoint')), metrics={**{'Recall@' + str(k): float(np.mean(rr <= k)) for k in [1, 5, 10, 20]}, 'NDCG@5': float(np.mean(np.where(rr <= 5, 1 / np.log2(rr + 1), 0))), 'MRR': float(np.mean(1 / rr))}, scope='independent extracted Main5 LSTPM against previous real inference; candidate identity unresolved where declared')
    result['reference_comparison_performed'] = ref is not None
    if ref is None:result['scope'] = 'fresh checkpoint forward; no historical prediction input'
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result))
    if return_prediction:
        return probs, ids, labels, result
if __name__ == '__main__':
    main()
