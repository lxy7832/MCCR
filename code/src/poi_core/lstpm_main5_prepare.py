"""Original Main5 fixed-cache context construction with explicit resources.
No model training. Original raw-row alignment checks remain mandatory.
"""
import pathlib,json
import numpy as np,pandas as pd,math,collections
LIMITATIONS=[]
def load(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def require(condition,message):
 if not condition:raise ValueError('PROTOCOL_BLOCKED:'+message)
def build(city, resources, output):
    CITY = city
    E = pathlib.Path(output).resolve()
    E.mkdir(parents=True,exist_ok=True)
    resources = {k:pathlib.Path(v) for k,v in resources.items()}
    emitted = {}
    def atomic(path,value):
        emitted[str(pathlib.Path(path).relative_to(E))] = value
    def dump(path,value):
        emitted[str(pathlib.Path(path).relative_to(E))] = value
    def note(*args):pass
    cache = resources['encoded_cache']
    cut = load(cache / f'cut_traj_std_{CITY}_2_3_50_others_8_2.json')
    enc = load(cache / f'trajectory__std_{CITY}_2_3_LstpmEncoder_8_2_50.json')
    raw = pd.read_csv(resources['raw_checkins'])
    raw['event'] = np.arange(len(raw))
    raw['uid_original'] = raw.user_id.map({v: i for (i, v) in enumerate(sorted(raw.user_id.unique()))})
    raw['loc_original'] = raw.venue_id.map({v: i for (i, v) in enumerate(sorted(raw.venue_id.unique()))})
    raw['group'] = raw.trail_id.map({v: i for (i, v) in enumerate(sorted(raw.trail_id.unique()))})
    raw['dt'] = pd.to_datetime(raw.timestamp)
    raw['time_str'] = raw.dt.dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    raw['hour'] = raw.dt.dt.hour
    raw['weekday'] = raw.dt.dt.weekday
    raw['epoch'] = raw.dt.astype('int64') // 10 ** 9
    ordered = raw.sort_values(['user_id', 'dt', 'event'], kind='stable')
    regional = ordered.drop_duplicates('venue_id', keep='first').set_index('venue_id')
    require(np.isfinite(regional[['venue_city_latitude', 'venue_city_longitude']].to_numpy()).all(), 'missing legal regional metadata')
    require((regional.venue_city_latitude.abs() <= 90).all() and (regional.venue_city_longitude.abs() <= 180).all(), 'invalid regional coordinate range')
    conflict_ids = [int(v) for (v, g) in raw.groupby('venue_id', sort=False) if len(g[['venue_city_latitude', 'venue_city_longitude']].drop_duplicates()) > 1]
    atomic(E / 'results/REGIONAL_COUNTS.json', {'conflicting_pois': len(conflict_ids), 'real_missing_pois': int(regional[['latitude', 'longitude']].isna().any(axis=1).sum()), 'regional_pois': len(regional), 'rule': 'raw user/time/original row; keep-first'})
    region_manifest = []
    raw_lookup = {(int(u), int(g)): df for ((u, g), df) in raw.groupby(['uid_original', 'group'], sort=False)}
    locmap = {}
    records = {s: [] for s in ['train', 'val', 'test']}
    all_events = {}
    n = 0
    held_catalog = {}
    for (encoded_uid, (ukey, trajs)) in enumerate(cut.items()):
        history = []
        hgroups = []
        hevents = []
        queries = []
        for (j, traj) in enumerate(trajs):
            group = int(traj[0][0])
            rows = raw_lookup[int(ukey), group]
            require(len(rows) == len(traj), 'trajectory raw length mismatch')
            pois = []
            events = []
            tims = []
            for (point, (_, row)) in zip(traj, rows.iterrows()):
                require(int(point[4]) == int(row.loc_original) and point[2] == row.time_str, 'raw point mismatch')
                loc = int(point[4])
                if loc not in locmap:
                    locmap[loc] = len(locmap)
                poi = locmap[loc]
                eid = int(row.event)
                pois.append(poi)
                events.append(eid)
                tims.append(int(row.hour) + (24 if int(row.weekday) > 4 else 0))
                region = regional.loc[row.venue_id]
                require(pd.notna(row.venue_category_id_code), 'missing legal Context15 category metadata')
                event = {'id': eid, 'poi': poi, 'user': encoded_uid, 'category': int(row.venue_category_id_code), 'latitude': float(region.venue_city_latitude), 'longitude': float(region.venue_city_longitude), 'hour': int(row.hour), 'weekday': int(row.weekday), 'epoch': int(row.epoch), 'group': group}
                all_events[eid] = event
                if poi in held_catalog:
                    old = held_catalog[poi]
                    require(np.allclose([old['latitude'], old['longitude']], [event['latitude'], event['longitude']], atol=1e-06, rtol=0, equal_nan=True), 'regional catalog not fixed')
                else:
                    held_catalog[poi] = event.copy()
                    region_manifest.append({'raw_poi_id': int(row.venue_id), 'libcity_original_location': loc, 'libcity_encoded_poi_id': poi, 'venue_city_latitude': event['latitude'], 'venue_city_longitude': event['longitude'], 'selected_source_event': int(region.event), 'regional_conflict': int(row.venue_id) in conflict_ids, 'real_coordinates_missing': pd.isna(row.latitude) or pd.isna(row.longitude), 'rule': 'sort(raw_user_id,timestamp,original_row), then raw_poi keep=first'})
            if j:
                for k in range(1, len(pois)):
                    trace = enc['encoded_data'][ukey][len(queries)]
                    require(trace[0] == history and trace[2] == pois[:k] and (trace[3] == tims[:k]) and (trace[6] == pois[k]) and (trace[7] == encoded_uid), 'official encoding/query alignment')
                    queries.append({'qid': n, 'group': group, 'events': events[:k], 'target_event': events[k], 'history_groups': list(hgroups), 'history_events': [list(v) for v in hevents], 'trace': trace})
                    n += 1
            history.append(pois)
            hgroups.append(group)
            hevents.append(events)
        require(len(queries) == len(enc['encoded_data'][ukey]), 'per-user count mismatch')
        a = math.ceil(len(queries) * 0.7)
        b = math.ceil(len(queries) * 0.8)
        for (s, qs) in [('train', queries[:a]), ('val', queries[a:b]), ('test', queries[b:])]:
            for q in qs:
                q['split'] = s
            records[s].extend(qs)
    require([len(records[s]) for s in ['train', 'val', 'test']] == [load(resources['counts'])[k] for k in ['train_samples', 'validation_samples', 'test_samples']], 'official split counts changed')
    require(len(locmap) + 1 == enc['data_feature']['loc_size'], 'POI mapping width')
    from sklearn.model_selection import GroupKFold
    tr = records['train']
    groups = np.array([q['group'] for q in tr])
    folds = {}
    for (f, (_, ix)) in enumerate(GroupKFold(3).split(np.zeros(len(tr)), groups=groups)):
        for i in ix:
            tr[int(i)]['fold'] = f
            folds[int(tr[int(i)]['group'])] = f
    rows = []
    for s in records:
        for q in records[s]:
            rows.append({'qid': q['qid'], 'split': s, 'group': q['group'], 'target_event': q['target_event'], 'label': q['trace'][6], 'fold': q.get('fold', -1)})
    pd.DataFrame(rows).to_csv(E / 'QUERY_MANIFEST.csv', index=False)
    atomic(E / 'FOLD_ASSIGNMENTS.json', folds)
    atomic(E / 'POI_MAPPING.json', locmap)
    pd.DataFrame(region_manifest).to_csv(E / 'REGIONAL_POI_MAPPING.csv', index=False)
    data = {'records': records, 'events': all_events, 'catalog': held_catalog, 'feature': enc['data_feature'], 'pad_item': enc['pad_item']}
    dump(E / 'data.pkl', data)
    audit = {'status': 'PASS', 'counts': {s: len(v) for (s, v) in records.items()}, 'exact_official_query_alignment': True, 'poi_output_width': enc['data_feature']['loc_size'], 'groups': len(folds), 'existing_oof': 'NONE', 'limitations': LIMITATIONS}
    atomic(E / 'results/PREPARE_AUDIT.json', audit)
    note('03_CONTEXT15_LEAKAGE_AUDIT.md', '# Context15 protocol (pre-registered)\n\nAll 15 formulas/order are copied unchanged. Coordinates are official venue_city regional representatives, not exact POI positions. A fixed catalog snapshot is selected by raw-user/time/input-order keep-first, without target-label or accuracy selection; its availability as static deployment metadata is an assumption, for the recorded per-city conflicting venues. Original LibCity identities and splits remain unchanged. TRAIN target rows alone fit counts/scaler; TRAIN uses LOO. Query clock is last observed event.\n\n' + '\n'.join(('- ' + s for s in LIMITATIONS)) + '\n\nFeature and LOO runtime audit is pending; this document is not a result PASS.\n')
    return emitted
