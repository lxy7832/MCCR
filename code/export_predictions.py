"""Export TEST probabilities from an actual checkpoint forward."""
import argparse
import importlib
import json
import pathlib
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=['sthgcn', 'lstpm', 'lstpm_nyc'])
    parser.add_argument('--config', required=True, type=pathlib.Path)
    parser.add_argument('--output', required=True, type=pathlib.Path)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    args = parser.parse_args()
    path = args.config.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    spec = json.loads(path.read_text(encoding='utf-8-sig'))
    for key, value in list(spec['resources'].items()):
        if value is not None:
            spec['resources'][key] = str((path.parent / value).resolve())
    spec['evaluation_split'] = args.split
    spec['resources'].pop('reference_prediction', None)
    spec.pop('reference_prediction_sha256', None)
    spec.get('sha256', {}).pop('reference_prediction', None)
    effective = output / 'effective_config.json'
    effective.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf-8')
    module = importlib.import_module('run_' + args.model)
    probabilities, ids, labels, result = module.main(effective, output / 'forward', return_prediction=True)
    if result['reference_comparison_performed']:
        raise RuntimeError('Unexpected reference probability input')
    np.savez_compressed(output / (args.split + '_predictions.npz'), sample_id=ids,
                        labels=labels, probabilities=probabilities)
    (output / 'export.json').write_text(json.dumps({'split': args.split.upper(),
        'prediction_source': 'checkpoint_forward', 'n_test': len(ids),
        'probability_shape': list(probabilities.shape)}), encoding='utf-8')

if __name__ == '__main__':
    main()
