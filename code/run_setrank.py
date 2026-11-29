import argparse, pathlib, json, sys, zipfile, pickletools
import numpy as np, torch
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from poi_core.io import safe_torch, sha
from poi_core.setrank import SetRank

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    cp = pathlib.Path(a.config).resolve()
    spec = json.loads(cp.read_text(encoding='utf-8-sig'))
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    def resource(k):
        path = (cp.parent / spec['resources'][k]).resolve()
        assert sha(path) == spec['sha256'][k], k
        return path
    ck = resource('checkpoint')
    with zipfile.ZipFile(ck) as z:
        name = next((n for n in z.namelist() if n.endswith('/data.pkl')))
        raw = z.read(name)
        cut = next((pos for (op, arg, pos) in pickletools.genops(raw) if arg == 'hyperparameters'))
        trimmed = (raw[:cut] + b'u.').replace(b'cnumpy._core.multiarray\n_reconstruct\n', b'cnumpy.core.multiarray\n_reconstruct\n')
        list(pickletools.genops(trimmed))
        temp = out / 'numeric_checkpoint.zip'
        with zipfile.ZipFile(temp, 'w') as f:
            for item in z.infolist():
                f.writestr(item, trimmed if item.filename == name else z.read(item.filename))
    obj = safe_torch(temp)
    data = np.load(resource('data'), allow_pickle=False)
    ref = np.load(resource('reference_prediction'), allow_pickle=False)
    cfg = json.loads(resource('model_config').read_text(encoding='utf-8-sig'))
    torch.set_num_threads(4)
    assert torch.cuda.is_available()

    def deny(*a, **k):
        raise RuntimeError('INFERENCE_ONLY')
    torch.Tensor.backward = deny
    torch.autograd.backward = deny
    model = SetRank(**{k: cfg[k] for k in ['hidden', 'heads', 'blocks', 'num_induced', 'gaussian_kernels', 'dropout']}).cuda()
    model.load_state_dict(obj['model_state_dict'], strict=True)
    model.eval()
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    for key in ['mean', 'scale', 'var', 'n_samples_seen']:
        setattr(scaler, key + '_', obj['scaler_' + key])
    scaler.n_features_in_ = 16
    raw = data['test_features'].astype(np.float32)
    x = scaler.transform(raw.reshape(-1, 16)).reshape(raw.shape).astype(np.float32)
    bs = int(cfg['batch_size'])
    with torch.inference_mode():
        scores = np.concatenate([model(torch.as_tensor(x[i:i + bs], device='cuda')).float().cpu().numpy() for i in range(0, len(x), bs)])
    assert np.array_equal(data['test_sample_id'], ref['sample_id']) and np.array_equal(data['test_candidates'], ref['candidate_ids'])
    refkey = 'scores' if 'scores' in ref else 'candidate_scores'
    order = np.argsort(-scores, axis=1, kind='stable')
    tops = np.take_along_axis(data['test_candidates'], order, axis=1)
    np.savez_compressed(out / 'compact_predictions.npz', sample_id=data['test_sample_id'], scores=scores, top20=tops)
    result = dict(n_test=len(x), strict_load=True, scores_exact=bool(np.array_equal(scores, ref[refkey])), max_abs_score_error=float(np.max(np.abs(scores - ref[refkey]))), top20_order_equal=int(np.sum(np.all(tops == ref['top20'], axis=1))), scope='frozen cache to SetRank output; not Base end-to-end')
    for k in spec['resources']:
        resource(k)
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))
    temp.unlink()
if __name__ == '__main__':
    main()
