"""Independent NYC LSTPM inference from explicit, SHA-bound resources."""
import argparse, pathlib, sys, json, random
import numpy as np, torch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import sha, safe_pickle, safe_torch, load_probs

def main(config_path=None, output_path=None, return_prediction=False):
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args() if config_path is None else argparse.Namespace(config=str(config_path), output=str(output_path))
    cp = pathlib.Path(a.config).resolve()
    spec = json.loads(cp.read_text(encoding='utf-8-sig'))
    if spec.get('evaluation_split', 'test') != 'test' and spec['resources'].get('reference_prediction'):
        raise ValueError('Alternate split requires its own reference configuration')
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def resource(k):
        v = (cp.parent / spec['resources'][k]).resolve()
        assert sha(v) == spec['sha256'][k], k
        return v
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src/lstpm_nyc_runtime'))
    import lstpm_adapter as adapter, lstpm_vectorized as vector
    data = safe_pickle(resource('data'))
    payload = safe_torch(resource('checkpoint'))
    prior = priorids = priorlabels = None
    if spec['resources'].get('reference_prediction'):
        (prior, priorids, priorlabels) = load_probs(resource('reference_prediction'))
    split_name = spec.get('evaluation_split', 'test')
    if split_name not in ('train', 'val', 'test'):
        raise ValueError('Unsupported evaluation split')
    records = data[split_name]
    ids = np.asarray([r['sample_id'] for r in records])
    labels = np.asarray([r['target'] for r in records])
    if priorids is not None:
        assert np.array_equal(ids, priorids)
    if priorlabels is not None:
        assert np.array_equal(labels, priorlabels)
    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    def deny(*a, **k):
        raise RuntimeError('INFERENCE_ONLY')
    torch.Tensor.backward = deny
    torch.autograd.backward = deny
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    m = adapter.LSTPMAdapter(payload['config'], data['width'], data['tim_sim_matrix'], device='cuda', history_policy='current_prefix_only')
    vector.enable_vectorized(m)
    m.load_state_dict(payload['model_state_dict'], strict=True)
    m.eval()
    arrays = []
    with torch.inference_mode():
        for i in range(0, len(ids), 20):
            arrays.append(m.predict_canonical(m.collate(records[i:i + 20])).cpu().numpy())
    lp = np.concatenate(arrays)
    prob = np.exp(lp.astype(np.float64))
    prob /= prob.sum(1, keepdims=True)
    rank = np.argsort(-prob, axis=1, kind='stable')
    old = np.argsort(-prior, axis=1, kind='stable') if prior is not None else None
    rr = np.argmax(rank == labels[:, None], axis=1) + 1
    np.savez_compressed(out / 'compact_predictions.npz', sample_id=ids, top20=rank[:, :20], target_rank=rr)
    result = dict(n_test=len(ids), strict_load=True, batch_size=20, reference_probability_exact=(bool(np.array_equal(prob, prior)) if prior is not None else None), max_abs_probability_error=(float(np.max(np.abs(prob - prior))) if prior is not None else None), top1_equal=(int(np.sum(rank[:, 0] == old[:, 0])) if prior is not None else None), top20_order_equal=(int(np.sum(np.all(rank[:, :20] == old[:, :20], axis=1))) if prior is not None else None), metrics={**{'Recall@' + str(k): float(np.mean(rr <= k)) for k in [1, 5, 10, 20]}, 'NDCG@5': float(np.mean(np.where(rr <= 5, 1 / np.log2(rr + 1), 0))), 'MRR': float(np.mean(1 / rr))}, scope='extracted NYC entry versus previous real checkpoint forward; historical numeric equivalence separate')
    for k in spec['resources']:
        resource(k)
    result['reference_comparison_performed'] = prior is not None
    if prior is None:result['scope'] = 'fresh checkpoint forward; no historical prediction input'
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result))
    if return_prediction:
        return prob, ids, labels, result
if __name__ == '__main__':
    main()
