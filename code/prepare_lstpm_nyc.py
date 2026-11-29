"""Build the formal NYC causal records with explicit paths; no model training."""
import argparse, pathlib, sys, json, pickle, hashlib, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
import numpy as np
from poi_core.io import sha, safe_pickle
from lstpm_nyc_runtime import lstpm_data

def compare(a, b, path='root'):
    if isinstance(a, np.ndarray):
        return None if isinstance(b, np.ndarray) and a.dtype == b.dtype and (a.shape == b.shape) and np.array_equal(a, b, equal_nan=True) else path
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return path + ':keys'
        for k in a:
            error = compare(a[k], b[k], path + '.' + str(k))
            if error:
                return error
        return None
    if isinstance(a, (list, tuple)):
        if type(a) != type(b) or len(a) != len(b):
            return path + ':sequence'
        for (i, (x, y)) in enumerate(zip(a, b)):
            error = compare(x, y, path + '[' + str(i) + ']')
            if error:
                return error
        return None
    return None if type(a) == type(b) and a == b else path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--write-records', action='store_true')
    a = p.parse_args()
    cp = pathlib.Path(a.config).resolve()
    spec = json.loads(cp.read_text(encoding='utf-8-sig'))
    out = pathlib.Path(a.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    resources = {k: str((cp.parent / v).resolve()) if k != 'width' else v for (k, v) in spec['resources'].items()}

    def verify():
        for entry in spec['files']:
            v = (cp.parent / entry['path']).resolve()
            assert sha(v) == entry['sha256'], str(v)
    verify()
    lstpm_data.configure(resources)
    start = time.monotonic()
    print('REBUILD_STARTED', flush=True)
    records = lstpm_data.build_records('nyc')
    print('REBUILD_FINISHED', flush=True)
    reference = safe_pickle(resources['reference_records'])
    actual = dict(records)
    historical = dict(reference)
    actual.pop('cache_signature', None)
    historical.pop('cache_signature', None)
    error = compare(actual, historical)
    result = dict(status='PASS' if error is None else 'DIFFERENT', first_difference=error, counts={k: len(records[k]) for k in ['train', 'val', 'test']}, width=records['width'], comparison='recursive full train/val/test records, time similarity and audit; cache_signature excluded because extraction changes source filename/hash', elapsed_seconds=time.monotonic() - start, model_training=False, source_data_unchanged=True)
    verify()
    if a.write_records:
        with (out / 'full_records.pkl').open('wb') as f:
            pickle.dump(records, f, protocol=4)
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
    if error:
        raise SystemExit(2)
if __name__ == '__main__':
    main()
