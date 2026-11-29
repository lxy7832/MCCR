"""Research implementation."""
import copy
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    import argparse
    parser = argparse.ArgumentParser(description='New isolated Main5 LSTPM fold protocol; not historical OOF equality')
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--training-config')
    parser.add_argument('--max-batches', type=int)
    parser.add_argument('--max-validation-batches', type=int)
    args = parser.parse_args()
    if args.max_batches is not None and args.max_batches < 1:
        parser.error('--max-batches must be positive')
    if args.max_validation_batches is not None and (args.max_validation_batches < 1 or args.max_batches is None):
        parser.error('truncated validation requires positive smoke training limit')
    prepare_only = args.prepare_only
    code = Path(__file__).resolve().parent
    config_path = Path(args.config).resolve()
    base = json.loads(config_path.read_text(encoding='utf-8-sig'))
    data_path = (config_path.parent / base['resources']['data']).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(code / 'src'))
    from poi_core.io import safe_pickle, sha
    expected = base.get('sha256', {}).get('data')
    if not expected or sha(data_path) != expected:
        raise ValueError('Input records must match the config SHA256')
    source = safe_pickle(data_path)
    queries = {q["qid"]: q for q in source["records"]["train"]}
    training = {'epochs': base['model_config']['max_epoch']}
    if args.training_config:
        training.update(json.loads(Path(args.training_config).read_text(encoding='utf-8-sig')))
    training_path = output / 'training_config.json'
    training_path.write_text(json.dumps(training, indent=2))
    summaries = []

    for fold in range(3):
        held_groups = {q['group'] for q in source['records']['train'] if q['fold'] == fold}
        holdout = [q for q in source['records']['train'] if q['fold'] == fold]
        folded = copy.deepcopy(source)
        for split in ('train', 'val'):
            retained = []
            for q in folded['records'][split]:
                if q['group'] in held_groups:
                    continue
                keep = [i for i,g in enumerate(q['history_groups']) if g not in held_groups]
                if not keep:
                    raise RuntimeError('Historical formal fold has empty history')
                for index in (0,1,5):
                    q['trace'][index] = [q['trace'][index][i] for i in keep]
                q['history_groups'] = [q['history_groups'][i] for i in keep]
                q['history_events'] = [q['history_events'][i] for i in keep]
                retained.append(q)
            folded['records'][split] = retained
        forbidden = {q['target_event'] for split in ('val','test') for q in source['records'][split]}
        training_events = set()
        for q in folded['records']['train']:
            training_events.update(q['events'])
            training_events.add(q['target_event'])
            for events in q['history_events']:
                training_events.update(events)
        assert not training_events.intersection(forbidden)
        assert not any(source['events'][i]['group'] in held_groups for i in training_events)
        slots = [set() for _ in range(48)]
        for eid in training_events:
            event = source['events'][eid]
            slot = int(event['hour']) + (24 if int(event['weekday']) > 4 else 0)
            slots[slot].add(int(event['poi']))
        matrix = np.eye(48, dtype=np.float64)
        for i in range(48):
            for j in range(i + 1, 48):
                union = slots[i] | slots[j]
                matrix[i,j] = matrix[j,i] = len(slots[i] & slots[j]) / len(union) if union else 0.0
        folded['feature']['tim_sim_matrix'] = matrix.tolist()
        fold_dir = output / f"fold{fold}"
        fold_dir.mkdir(parents=True, exist_ok=False)
        records_path = fold_dir / "records.pkl"
        with records_path.open("xb") as stream:
            pickle.dump(folded, stream, protocol=4)
        config = copy.deepcopy(base)
        config["resources"]["data"] = str(records_path)
        config["sha256"] = {"data": sha(records_path)}
        config_path = fold_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2))
        if prepare_only:
            summaries.append(dict(fold=fold, train_queries=len(folded["records"]["train"]),
                                  validation_queries=len(folded["records"]["val"]),
                                  heldout_queries=len(holdout), records_sha256=sha(records_path)))
            continue
        train_out = fold_dir / "training"
        command = [
            sys.executable, str(code / "train_lstpm.py"),
            "--config", str(config_path), "--training-config", str(training_path),
            "--output", str(train_out),
        ]
        if args.max_batches is not None: command += ["--max-batches", str(args.max_batches)]
        if args.max_validation_batches is not None: command += ["--max-validation-batches", str(args.max_validation_batches)]
        subprocess.run(command, check=True)
        result = json.loads((train_out / "result.json").read_text())
        assert result["validation_only_selection"] and not result["test_used_for_selection"]
        import torch
        from poi_core.lstpm import LSTPM
        from poi_core.batch import BatchPAD
        payload = torch.load(train_out / "checkpoint.pt", map_location="cpu", weights_only=False)
        model = LSTPM(dict(config["model_config"], device=torch.device("cuda:0")), folded["feature"]).cuda()
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()
        names = dict(history_loc="array of int", history_tim="array of int",
                     current_loc="int", current_tim="int", dilated_rnn_input_index="no_pad_int",
                     history_avg_distance="no_pad_float", target="int", uid="int")
        def batch(group):
            b = BatchPAD(names, folded["pad_item"], None)
            for q in group:
                b.append(copy.deepcopy(q["trace"]))
            b.padding()
            b.to_tensor(torch.device("cuda:0"))
            return b
        ids, labels, probs = [], [], []
        with torch.inference_mode():
            for start in range(0, len(holdout), 20):
                group = holdout[start:start + 20]
                scores = model.predict(batch(group))
                assert torch.isfinite(scores).all()
                ids.extend(q["qid"] for q in group)
                labels.extend(q["trace"][6] for q in group)
                probs.extend(np.exp(scores.cpu().numpy()).astype(np.float32))
        target = fold_dir / "heldout_predictions.npz"
        np.savez_compressed(target, qid=np.asarray(ids), labels=np.asarray(labels),
                            probabilities=np.asarray(probs, dtype=np.float32))
        assert len(set(ids)) == len(holdout)
        summaries.append(dict(fold=fold, train_queries=len(folded["records"]["train"]),
                              heldout_queries=len(holdout), best_epoch=result["best_epoch"],
                              validation_recall=result["best_validation_recall"],
                              batches=result["batches"], predictions=str(target),
                              records_sha256=sha(records_path),
                              checkpoint_sha256=sha(train_out / "checkpoint.pt"),
                              predictions_sha256=sha(target),
                              validation_queries=len(folded["records"]["val"]),
                              scope="Historical Main5 fold rules extracted from original backbone.py; numerical verification pending",
                              smoke_test=bool(args.max_batches or args.max_validation_batches)))
        print(json.dumps(summaries[-1]), flush=True)
    assert sum(x["heldout_queries"] for x in summaries) == len(source["records"]["train"])
    (output / "summary.json").write_text(json.dumps(summaries, indent=2))
    if not prepare_only:
        parts = []
        for fold in range(3):
            with np.load(output / f'fold{fold}' / 'heldout_predictions.npz', allow_pickle=False) as part:
                ids = part['qid'].copy()
                labels = part['labels'].copy()
                probs = part['probabilities'].copy()
            expected = sorted(q['qid'] for q in source['records']['train'] if q['fold'] == fold)
            if sorted(ids.tolist()) != expected or len(set(ids.tolist())) != len(ids):
                raise ValueError('Fold predictions missing or duplicate qid')
            if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-5):
                raise ValueError('Invalid held-out probabilities')
            if not all(int(label) == int(queries[int(qid)]['trace'][6]) for qid, label in zip(ids, labels)):
                raise ValueError('Held-out labels differ from bound source')
            parts.append((ids, labels, probs, np.full(len(ids), fold, dtype=np.int64)))
        ids, labels, probs, folds = [np.concatenate([part[i] for part in parts]) for i in range(4)]
        order = np.argsort(ids, kind='stable')
        if ids[order].tolist() != sorted(queries):
            raise ValueError('Combined OOF identity coverage mismatch')
        target = output / 'oof_predictions.npz'
        np.savez_compressed(target, sample_id=ids[order], qid=ids[order], labels=labels[order],
                            probabilities=probs[order], fold_id=folds[order])
        result = dict(status='SMOKE_EXECUTION_PASS' if args.max_batches else 'NEW_PROTOCOL_OOF_COMPLETE',
                      queries=len(ids), all_source_train_qids_once=True,
                      identity_namespace='Main5 LSTPM qid; not STHGCN row index',
                      output_sha256=sha(target), seed=base['seed'],
                      smoke_test=bool(args.max_batches or args.max_validation_batches),
                      historical_oof_equivalence=False, fold_reports=summaries)
        (output / 'result.json').write_text(json.dumps(result, indent=2))



if __name__ == "__main__":
    main()
