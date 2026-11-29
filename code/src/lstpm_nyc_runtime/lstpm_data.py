"""Causal fixed-split records for the unchanged LibCity LSTPM."""
from __future__ import annotations
import hashlib, json, pickle, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda : f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    tmp.replace(p)

RESOURCES = {}
def configure(resources):
 global RESOURCES
 RESOURCES = {k:Path(v) for k,v in resources.items() if k != 'width'}
 RESOURCES['width'] = int(resources['width'])
def city_paths(city):
 if city != 'nyc':raise ValueError('This is the formal NYC dedicated protocol')
 return RESOURCES['data'],RESOURCES['assignment']
def canonical_width(city):
 if city != 'nyc':raise ValueError(city)
 return RESOURCES['width']

def distances(a, b):
    a = np.radians(np.asarray(a, dtype=float))
    b = np.radians(np.asarray(b, dtype=float))
    d = b - a
    x = np.sin(d[..., 0] / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(d[..., 1] / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(x, 0, 1)))

def load_city(city):
    (d, a) = city_paths(city)
    return {'train': pd.read_csv(d / 'train_sample.csv'), 'val': pd.read_csv(d / 'validate_sample.csv'), 'test': pd.read_csv(d / 'test_sample.csv'), 'sample': pd.read_csv(d / 'sample.csv'), 'assignment': pd.read_csv(a).sort_values('sample_id').reset_index(drop=True), 'width': canonical_width(city)}

def build_records(city, fold=None):
    """Every target remains an original split row. OOF training uses only nonheldout terminal IDs.
 History consists solely of completed allowed TRAIN sessions ending before the current session starts.
 Current prefixes follow canonical rank/time masks. No val/test event enters history statistics.
 """
    unit = 'full' if fold is None else f'fold{fold}'
    cache = None
    (d, assignment_path) = city_paths(city)
    cache_signature = {str(q): sha256(q) for q in [Path(__file__), RESOURCES['protocol'], RESOURCES['event_origin'], assignment_path] + [d / n for n in ['sample.csv', 'train_sample.csv', 'validate_sample.csv', 'test_sample.csv', 'label_encoding.pkl']]}
    v = load_city(city)
    s = v['sample']
    a = v['assignment']
    t = v['train']
    width = v['width']
    for sp in ['train', 'val', 'test']:
        if not v[sp].check_ins_id.is_unique:
            raise ValueError('duplicate checkin in ' + sp)
        if not v[sp].PoiId.between(0, width - 1).all():
            raise ValueError('label mapping outside canonical vocabulary')
    ids = {sp: set(v[sp].check_ins_id.astype(int)) for sp in ['train', 'val', 'test']}
    if ids['train'] & ids['val'] or ids['train'] & ids['test'] or ids['val'] & ids['test']:
        raise ValueError('split labels overlap')
    if not np.array_equal(t.iloc[a.sample_id].query_pseudo_session_trajectory_id.to_numpy(int), a.trajectory_id.to_numpy(int)):
        raise ValueError('assignment group mismatch')
    if not np.array_equal(t.iloc[a.sample_id].PoiId.to_numpy(int), a.label.to_numpy(int)):
        raise ValueError('assignment label mismatch')
    train_groups = set(t.query_pseudo_session_trajectory_id.astype(int))
    held = set() if fold is None else set(a.loc[a.fold_id == fold, 'trajectory_id'].astype(int))
    allowed = train_groups if fold is None else set(a.loc[a.fold_id != fold, 'trajectory_id'].astype(int))
    if held & allowed:
        raise ValueError('OOF heldout group enters training')
    inner = set()
    if fold is not None:
        ranked = sorted(allowed, key=lambda g: hashlib.sha256(f'NYC_STRICT_V2_INNER_1_{fold}_{g}'.encode()).hexdigest())
        inner = set(ranked[:max(1, len(ranked) // 10)])
        allowed -= inner
        if not allowed or held & inner or held & allowed or inner & allowed:
            raise ValueError('PROTOCOL_BLOCKED: inner split')
    meta = s.set_index('check_ins_id', verify_integrity=True)
    (lat, lon) = ('latitude', 'longitude') if 'latitude' in s.columns else ('Latitude', 'Longitude')
    poimeta = s.drop_duplicates('PoiId').set_index('PoiId')
    coords = np.zeros((width, 2), dtype=float)
    for (p, row) in poimeta.iterrows():
        xy = np.array([row[lat], row[lon]], float)
        if not np.isfinite(xy).all():
            xy = np.array([row['Latitude'], row['Longitude']], float)
        if not np.isfinite(xy).all():
            raise ValueError('nonfinite POI metadata in both coordinate sources')
        coords[int(p)] = xy
    sessions = {}
    for (gid, g) in s.groupby('pseudo_session_trajectory_id', sort=False):
        g = g.sort_values(['pseudo_session_trajectory_rank', 'UTCTimeOffsetEpoch', 'check_ins_id'])
        ts = pd.to_datetime(g.UTCTimeOffset)
        tm = (ts.dt.hour + (ts.dt.dayofweek >= 5) * 24).to_numpy(int)
        sessions[int(gid)] = {'loc': g.PoiId.to_numpy(int).tolist(), 'tim': tm.tolist(), 'epoch': g.UTCTimeOffsetEpoch.to_numpy(np.int64), 'rank': g.pseudo_session_trajectory_rank.to_numpy(int), 'checks': g.check_ins_id.to_numpy(float), 'uid': int(g.UserId.iloc[0]), 'start': int(g.UTCTimeOffsetEpoch.min()), 'end': int(g.UTCTimeOffsetEpoch.max())}
    origin = pd.read_csv(RESOURCES['event_origin'])
    train_events = set(origin.loc[origin.original_split == 'train', 'check_ins_id'].astype(int))
    forbidden = set(s.check_ins_id.astype(int)) - train_events
    if not set(t.check_ins_id.astype(int)) <= train_events:
        raise ValueError('PROTOCOL_BLOCKED: training query outside original TRAIN')
    if fold is not None:
        forbidden |= set(t.loc[t.query_pseudo_session_trajectory_id.astype(int).isin(held | inner), 'check_ins_id'].astype(int))
    history_sessions = {}
    removed_events = 0
    for gid in allowed:
        original = sessions[gid]
        keep = [i for (i, c) in enumerate(original['checks']) if int(c) not in forbidden]
        removed_events += len(original['checks']) - len(keep)
        if not keep:
            continue
        h = dict(original)
        for k in ['loc', 'tim']:
            h[k] = [original[k][i] for i in keep]
        for k in ['epoch', 'rank', 'checks']:
            h[k] = original[k][keep]
        h['end'] = int(h['epoch'].max())
        history_sessions[gid] = h
        if set(map(int, h['checks'])) & forbidden:
            raise ValueError('forbidden event in training history')
    byuser = defaultdict(list)
    for gid in sorted(history_sessions):
        rec = history_sessions[gid]
        byuser[rec['uid']].append((rec['end'], gid))
    for uid in byuser:
        byuser[uid].sort()
    time_sets = [set() for _ in range(48)]
    for gid in history_sessions:
        for (loc, slot) in zip(history_sessions[gid]['loc'], history_sessions[gid]['tim']):
            time_sets[slot].add(loc)
    sim = np.eye(48, dtype=np.float32)
    for i in range(48):
        for j in range(i + 1, 48):
            union = time_sets[i] | time_sets[j]
            sim[i, j] = sim[j, i] = len(time_sets[i] & time_sets[j]) / len(union) if union else 0
    stats = defaultdict(int)

    def encode(frame, rows, split):
        out = []
        for sid in rows:
            q = frame.iloc[int(sid)]
            m = meta.loc[q.check_ins_id]
            gid = int(q.query_pseudo_session_trajectory_id)
            cur = sessions[gid]
            mask = (cur['rank'] < int(m.pseudo_session_trajectory_rank)) & (cur['epoch'] <= int(q.UTCTimeOffsetEpoch) if city == 'nyc' else cur['epoch'] < int(q.UTCTimeOffsetEpoch))
            idx = np.flatnonzero(mask)
            if not len(idx):
                raise ValueError(f'empty current prefix {city} {split} {sid}')
            if split == 'train' and (not set((int(cur['checks'][i]) for i in idx)) <= train_events):
                raise ValueError('PROTOCOL_BLOCKED: training prefix origin')
            loc = [cur['loc'][i] for i in idx]
            tim = [cur['tim'][i] for i in idx]
            di = [0] * len(loc)
            for k in range(1, len(loc)):
                ds = np.round(distances(coords[loc[k]], coords[np.array(loc[:k][::-1])]), 3)
                di[k] = k - 1 - int(np.argmin(ds))
            histories = [h for (end, h) in byuser[int(q.UserId)] if end < cur['start'] and h != gid]
            hl = [history_sessions[h]['loc'] for h in histories]
            ht = [history_sessions[h]['tim'] for h in histories]
            hd = [max(1.0, round(float(distances(np.mean(coords[history_sessions[h]['loc']], axis=0), coords[loc[-1]])), 3)) for h in histories]
            stats[split + '_queries'] += 1
            stats[split + '_prefix_fallback'] += int(not hl)
            out.append({'current_loc': loc, 'current_tim': tim, 'history_loc': hl, 'history_tim': ht, 'history_avg_distance': hd, 'dilated_rnn_input_index': di, 'target': int(q.PoiId), 'uid': int(q.UserId), 'sample_id': int(sid), 'query_id': f'{split}:{sid}', 'trajectory_id': gid, 'history_groups': histories, 'max_history_epoch': max([history_sessions[h]['end'] for h in histories], default=-1), 'query_epoch': int(q.UTCTimeOffsetEpoch), 'current_start_epoch': cur['start'], 'current_checks': [int(cur['checks'][i]) for i in idx], 'last_observed_epoch': int(cur['epoch'][idx[-1]]), 'target_check': int(q.check_ins_id), 'history_checks': [[int(c) for c in history_sessions[h]['checks']] for h in histories]})
        return out
    trainids = np.arange(len(t)) if fold is None else a.loc[a.trajectory_id.isin(allowed), 'sample_id'].to_numpy(int)
    records = {'train': encode(t, trainids, 'train'), 'val': encode(v['val'], np.arange(len(v['val'])), 'val') if fold is None else encode(t, a.loc[a.trajectory_id.isin(inner), 'sample_id'].to_numpy(int), 'inner_val')}
    if fold is None:
        records['test'] = encode(v['test'], np.arange(len(v['test'])), 'test')
    else:
        records['heldout'] = encode(t, a.loc[a.fold_id == fold, 'sample_id'].to_numpy(int), 'heldout')
    report = {'city': city, 'unit': unit, 'width': width, 'allowed_train_groups': len(allowed), 'heldout_groups': len(held), 'group_overlap': len(allowed & held), 'original_train_queries': len(t), 'terminal_assignment_queries': len(a), 'query_counts': dict(stats), 'coordinate_source': [lat, lon], 'no_split_label_overlap': True, 'assignment_mapping_pass': True, 'history_train_only': True, 'forbidden_history_events': 0, 'excluded_val_test_or_heldout_events': removed_events, 'history_strictly_earlier_than_current_session': True, 'training_policy': 'all_original_train_queries' if fold is None else 'nonheldout_canonical_terminal_queries', 'fold_assignment_sha256': sha256(city_paths(city)[1]), 'input_sha256': {n: sha256(city_paths(city)[0] / n) for n in ['train_sample.csv', 'validate_sample.csv', 'test_sample.csv', 'sample.csv', 'label_encoding.pkl']}}
    used_events = [int(c) for h in history_sessions.values() for c in h['checks']]
    if not set(used_events) <= train_events:
        raise ValueError('PROTOCOL_BLOCKED: nonTRAIN fitted event')
    report['original_source_counts'] = {'train': len(used_events), 'val': 0, 'test': 0}
    report['event_origin_sha256'] = sha256(RESOURCES['event_origin'])
    report.update(checkpoint_selection='official fixed VAL' if fold is None else 'deterministic inner 10 percent of outer-training trajectory groups', inner_validation_groups=sorted(inner), actual_training_groups=sorted(allowed), heldout_group_ids=sorted(held), fitted_event_ids=used_events, inner_split_seed='sha256 NYC_STRICT_V2_INNER_1_fold_group', OOF_supervision='canonical terminal queries, fixed assignment unchanged')
    records.update({'width': width, 'tim_sim_matrix': sim, 'audit': report, 'cache_signature': cache_signature})
    return records
