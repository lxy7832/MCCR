"""Frozen-weight MCCR inference. Paths come exclusively from a branch JSON."""
import argparse, json, pathlib, sys, importlib, hashlib
import numpy as np, pandas as pd, torch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import safe_pickle, safe_torch, load_probs, sha
from poi_core.context import build_query_context
from poi_core.features import stable_topk, candidate_representation
from poi_core.loo import build_train_stats, with_transition_cache
from poi_core.scorer import MLPDirect, FittedScorer, score_rows
from poi_core.rerank import rerank_candidates
from poi_core.metrics import metrics_from_order
from poi_core.lstpm_context import tables, context, observed_contexts

def resolve_config(path):
    path = pathlib.Path(path).resolve()
    cfg = json.loads(path.read_text(encoding='utf-8'))
    roots = {k: (path.parent / pathlib.Path(v)).resolve() for (k, v) in cfg['roots'].items()}

    def resource(spec):
        if spec is None:
            return None
        return roots[spec['root']] / pathlib.Path(spec['path'])
    cfg['resolved'] = {k: resource(v) for (k, v) in cfg['resources'].items()}
    return cfg

def infer(cfg, output, limit=None, base_prediction=None):
    torch.set_num_threads(3)
    r = cfg['resolved']
    (p, ids, saved_y) = load_probs(r['probabilities']) if base_prediction is None else base_prediction
    assert len(np.unique(ids)) == len(ids) and np.isfinite(p).all()
    for (key, expected) in cfg.get('sha256', {}).items():
        if key in r and expected and not (key == 'probabilities' and base_prediction is not None):
            assert sha(r[key]) == expected, (key, 'SHA_MISMATCH')
    source = cfg['backbone']
    city = cfg['city']
    width = p.shape[1]
    if source != 'LSTPM' or city == 'nyc':
        assert np.array_equal(ids, np.arange(len(ids)))
    compact = importlib.import_module('poi_core.' + cfg.get('context_module', 'context')).compact_context
    if source == 'LSTPM' and city != 'nyc':
        d = safe_pickle(r['data'])
        (tr, sample) = tables(d)
        qs = d['records']['test']
        labels = np.asarray([q['trace'][6] for q in qs], dtype=np.int64)
        assert np.array_equal(ids, [q['qid'] for q in qs])
        assert width == d['feature']['loc_size']
        groups = set(tr.query_pseudo_session_trajectory_id.astype(int))
        contexts = [context(d, q) for q in qs]
    else:
        sample = pd.read_csv(r['data'] / 'sample.csv')
        tr = pd.read_csv(r['data'] / 'train_sample.csv')
        te = pd.read_csv(r['data'] / 'test_sample.csv')
        a = pd.read_csv(r['assignment'])
        groups = set(a.trajectory_id.astype(int))
        labels = te.PoiId.to_numpy(np.int64)
        contexts = observed_contexts(te, sample, ids) if source == 'LSTPM' else build_query_context(te, sample, ids, city=city)
    assert len(labels) == len(ids)
    if saved_y is not None:
        assert np.array_equal(labels, saved_y)
    stats = with_transition_cache(build_train_stats(tr, sample, groups, width))
    if limit:
        p = p[:limit]
        ids = ids[:limit]
        labels = labels[:limit]
        contexts = contexts[:limit]
    c = stable_topk(p, 20)
    features = [candidate_representation(p[i], cc, compact(cc, contexts[i], stats)) for (i, cc) in enumerate(c)]
    assert np.asarray(features).shape == (len(p), 20, 16) and np.isfinite(features).all()
    payload = safe_pickle(r['scorer']) if r['scorer'].suffix == '.pkl' else safe_torch(r['scorer'])
    state = payload.get('state_dict', payload.get('state', payload.get('model_state_dict', payload)))
    scaler = payload['scaler'] if cfg.get('embedded_scaler') else safe_pickle(r['scaler'])
    device = torch.device(cfg.get('device', 'cuda:0') if torch.cuda.is_available() else 'cpu')
    m = MLPDirect(16).to(device)
    m.load_state_dict(state, strict=True)
    m.eval()
    with torch.inference_mode():
        scores = score_rows(FittedScorer(m, scaler, device, 'MLPDirect'), features)
    order = rerank_candidates(p, c, scores)
    base = np.argsort(-p, axis=1, kind='stable')
    assert np.array_equal(order[:, 20:], base[:, 20:]) and np.array_equal(np.sort(order[:, :20], axis=1), np.sort(c, axis=1))
    result = dict(experiment_id=cfg['experiment_id'], chain=cfg['chain'], n_test=len(p), base_metrics=metrics_from_order(base, labels), mccr_metrics=metrics_from_order(order, labels), candidate_membership=True, tail_unchanged=True, input_sha256={k: sha(v) for (k, v) in r.items() if v and v.is_file() and not (k == 'probabilities' and base_prediction is not None)}, code_sha256={str(v): sha(v) for v in [pathlib.Path(__file__).resolve(), *pathlib.Path(__file__).resolve().parent.glob('src/poi_core/*.py')]}, diagnostic=cfg.get('diagnostic', False))
    result['prediction_source'] = 'fresh_checkpoint_in_memory' if base_prediction is not None else 'configured_prediction_file'
    if base_prediction is not None:
        result['fresh_probability_tensor_sha256'] = hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()
        result['fresh_sample_ids_sha256'] = hashlib.sha256(np.ascontiguousarray(ids).tobytes()).hexdigest()
    if r.get('canonical_rank'):
        ref = np.load(r['canonical_rank'], allow_pickle=False)
        if hasattr(ref, 'files'):
            rk = next((k for k in ['mccr_order', 'mccr_full_rank', 'ranking', 'order'] if k in ref.files), None)
            if rk:
                ref = ref[rk]
            else:
                raise ValueError('Unknown historical rank keys:' + str(ref.files))
        ref = ref[:len(labels)]
        assert ref.shape == order.shape
        result.update(historical_mccr_metrics=metrics_from_order(ref, labels), historical_rank_exact=bool(np.array_equal(order, ref)), historical_top1_equal=int(np.sum(order[:, 0] == ref[:, 0])), historical_top20_equal=int(np.sum(np.all(order[:, :20] == ref[:, :20], axis=1))))
    output = pathlib.Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'predictions.npz', sample_id=ids, labels=labels, base_top20=base[:, :20], mccr_top20=order[:, :20], candidate_scores=scores, base_target_rank=np.argmax(base == labels[:, None], axis=1) + 1, mccr_target_rank=np.argmax(order == labels[:, None], axis=1) + 1)
    result['output_sha256'] = sha(output / 'predictions.npz')
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    print(json.dumps(infer(resolve_config(args.config), args.output, args.limit), ensure_ascii=False))
