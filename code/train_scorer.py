"""Train the formal listwise MLP scorer on supplied candidate training features."""
import argparse
import json
import pathlib
import sys
import numpy as np
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / 'src'))
from mccr_training.scorer import fit_mlp

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(pathlib.Path(args.config).read_text(encoding='utf-8-sig'))
    data = np.load(args.data, allow_pickle=False)
    features = data['train_features']
    candidates = data['train_candidates']
    labels = data['train_labels']
    assert len(features) == len(candidates) == len(labels)
    assert features.shape[:2] == candidates.shape
    output = pathlib.Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    fitted = fit_mlp(list(features), list(candidates), labels,
                     config['learning_rate'], config['ranker_seed'],
                     config['epochs'], config['weight_decay'])
    torch.save({'model_state_dict': fitted.model.state_dict(),
                'scaler_mean': fitted.scaler.mean_,
                'scaler_scale': fitted.scaler.scale_,
                'scaler_var': fitted.scaler.var_,
                'training_config': config}, output / 'scorer.pt')
    (output / 'result.json').write_text(json.dumps({
        'training_queries': len(labels), 'epochs': config['epochs'],
        'input_dim': features.shape[-1], 'optimizer': 'Adam',
        'loss': 'candidate_listwise_cross_entropy'}), encoding='utf-8')

if __name__ == '__main__':
    main()
