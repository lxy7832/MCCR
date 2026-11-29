"""Independent STHGCN TEST forward. External resources are explicit config paths."""
import argparse, pathlib, json, sys, os, types
import numpy as np, pandas as pd, torch, yaml
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import safe_torch, safe_pickle, sha, load_probs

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

    def resource(key):
        return (cp.parent / pathlib.Path(spec['resources'][key])).resolve()
    runtime = pathlib.Path(__file__).resolve().parent / 'src/sthgcn_runtime'
    sys.path.insert(0, str(runtime))
    for key,expected in spec.get('sha256',{}).items():
        assert sha(resource(key))==expected,(key,'SHA_MISMATCH')
    source = resource('source_config')
    loaded = yaml.safe_load(source.read_text(encoding='utf-8-sig'))
    if isinstance(loaded.get('model_args'), dict):
        raw = loaded
    else:
        raw = yaml.safe_load(resource('default_config').read_text(encoding='utf-8-sig'))
        flat = loaded
        for (section, values) in raw.items():
            for key in values:
                if key in flat:
                    values[key] = flat[key]
    raw['run_args'].update(seed=int(spec['seed']), device='cuda:0', do_train=False, do_validate=False, do_test=True)
    cfg = types.SimpleNamespace(**{k: types.SimpleNamespace(**v) for (k, v) in raw.items()})
    cfg.model_args.sizes = [int(v) for v in str(cfg.model_args.sizes).split('-')]
    import utils
    utils.get_data_dir = lambda dataset_name: str(resource('data'))
    from utils.sys_util import seed_torch
    original = torch.load

    def guarded_load(path, *args, **kwargs):
        torch.load = original
        try:
            return safe_torch(path)
        finally:
            torch.load = guarded_load
    torch.load = guarded_load
    pd.read_pickle = lambda path, *args, **kwargs: safe_pickle(path)
    from dataset import LBSNDataset
    from layer import NeighborSampler
    from model import STHGCN

    def deny(*args, **kwargs):
        raise RuntimeError('INFERENCE_ONLY')
    torch.Tensor.backward = deny
    torch.autograd.backward = deny
    torch.set_num_threads(4)
    assert torch.cuda.is_available(), 'No silent CPU protocol substitution'
    ck = resource('checkpoint')
    assert sha(ck) == spec['checkpoint_sha256']
    seed_torch(int(spec['seed']))
    dataset = LBSNDataset(cfg)
    for k in ['spatial_slots', 'num_user', 'num_poi', 'num_category', 'padding_poi_id', 'padding_user_id', 'padding_poi_category', 'padding_hour_id', 'padding_weekday_id']:
        setattr(cfg.dataset_args, k, getattr(dataset, k))
    m = STHGCN(cfg).cuda()
    payload = guarded_load(ck)
    assert list(payload['sizes']) == cfg.model_args.sizes
    m.load_state_dict(payload['model_state_dict'], strict=True)
    m.eval()
    del payload
    for v in m.parameters():
        v.requires_grad_(False)
    split_name = spec.get('evaluation_split', 'test')
    if split_name not in ('train', 'val', 'test'):
        raise ValueError('Unsupported evaluation split')
    suffix = 'valid' if split_name == 'val' else split_name
    sampler = NeighborSampler(dataset.x, dataset.edge_index, dataset.edge_attr, intra_jaccard_threshold=cfg.model_args.intra_jaccard_threshold, inter_jaccard_threshold=cfg.model_args.inter_jaccard_threshold, edge_t=dataset.edge_t, edge_delta_t=dataset.edge_delta_t, edge_type=dataset.edge_type, sizes=cfg.model_args.sizes, sample_idx=getattr(dataset, 'sample_idx_' + suffix), node_idx=getattr(dataset, 'node_idx_' + suffix), edge_delta_s=dataset.edge_delta_s, max_time=getattr(dataset, 'max_time_' + suffix), label=getattr(dataset, 'label_' + suffix), batch_size=cfg.run_args.eval_batch_size, num_workers=cfg.run_args.num_workers, shuffle=False, pin_memory=True)
    has_reference = bool(spec['resources'].get('reference_prediction'))
    prior = priorids = None
    if has_reference:
        (prior, priorids, _) = load_probs(resource('reference_prediction'))
        assert sha(resource('reference_prediction')) == spec['reference_prediction_sha256']
    maxerr = 0.0
    exact = True
    count = 0
    top1 = 0
    top20 = 0
    target_ranks = []
    ordered_ids = []
    tops = []
    labels = pd.read_csv(resource('data') / {'train': 'train_sample.csv', 'val': 'validate_sample.csv', 'test': 'test_sample.csv'}[split_name]).PoiId.to_numpy(np.int64)
    if has_reference:
        assert np.array_equal(priorids, np.arange(len(labels)))
    probability_batches = []
    with torch.inference_mode():
        for row in sampler:
            ids = row.sample_idx.cpu().numpy().astype(np.int64)
            split = int(torch.max(row.adjs_t[1].storage.row()).item())
            row = row.to('cuda:0')
            (logits, _) = m(dict(x=row.x, edge_index=row.adjs_t, edge_attr=row.edge_attrs, split_index=split, delta_ts=row.edge_delta_ts, delta_ss=row.edge_delta_ss, edge_type=row.edge_types), label=torch.zeros_like(row.y[:, 0]), mode='test')
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            rank = np.argsort(-prob.astype(float), axis=1, kind='stable')
            if return_prediction:
                probability_batches.append(prob)
            if has_reference:
                ref = prior[ids]
                err = np.abs(prob.astype(float) - ref.astype(float))
                maxerr = max(maxerr, float(err.max()))
                exact = exact and np.array_equal(prob, ref)
                oldrank = np.argsort(-ref.astype(float), axis=1, kind='stable')
                top1 += int(np.sum(rank[:, 0] == oldrank[:, 0]))
                top20 += int(np.sum(np.all(rank[:, :20] == oldrank[:, :20], axis=1)))
            count += len(ids)
            tops.append(rank[:, :20])
            ordered_ids.append(ids)
            target_ranks.append(np.argmax(rank == labels[ids, None], axis=1) + 1)
    assert count == len(labels) and sha(ck) == spec['checkpoint_sha256']
    ids = np.concatenate(ordered_ids)
    ix = np.argsort(ids)
    assert np.array_equal(ids[ix], np.arange(len(labels)))
    rr = np.concatenate(target_ranks)[ix]
    np.savez_compressed(out / 'compact_predictions.npz', sample_id=ids[ix], top20=np.concatenate(tops)[ix], target_rank=rr)
    result = dict(n_test=count, reference_probability_exact=exact, max_abs_probability_error=maxerr, top1_equal=top1, top20_order_equal=top20, checkpoint_unchanged=True, strict_load=True, source_config_sha256=sha(resource('source_config')), default_config_sha256=sha(resource('default_config')), runtime_sha256={str(v.relative_to(runtime)): sha(v) for v in runtime.rglob('*.py')}, metrics={**{'Recall@' + str(k): float(np.mean(rr <= k)) for k in [1, 5, 10, 20]}, 'NDCG@5': float(np.mean(np.where(rr <= 5, 1 / np.log2(rr + 1), 0))), 'MRR': float(np.mean(1 / rr))}, scope='NYC independent extracted forward against previous actual checkpoint inference, not proof of Main5 historical exporter recovery')
    result['reference_comparison_performed'] = has_reference
    if not has_reference:
        for key in ['reference_probability_exact','max_abs_probability_error','top1_equal','top20_order_equal']:result[key] = None
        result['scope'] = 'fresh checkpoint forward; no historical prediction input'
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
    torch.load = original
    if return_prediction:
        return np.concatenate(probability_batches)[ix], ids[ix], labels, result
if __name__ == '__main__':
    main()
