"""Research implementation."""
from __future__ import annotations
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence
import torch
import torch.nn.functional as F
from torch import nn
SOURCE_PATH = Path(__file__).resolve().parents[1] / 'lstpm_runtime/LSTPM.py'
ABSTRACT_PATH = Path(__file__).resolve().parents[1] / 'lstpm_runtime/abstract_model.py'
SOURCE_COMMIT = 'e9248ffe5d22fe7f730e47cda15ac779fb03b032'
MASSIVE_STEPS_COMMIT = '233aaee03230ec830e18051abfca778e2a39c4b4'
DEFAULT_CONFIG = {'hidden_size': 500, 'emb_size': 500, 'dropout': 0.8, 'window_size': 24, 'cut_method': 'same_date', 'learning_rate': 0.0001, 'L2': 1e-06, 'batch_size': 20, 'max_epoch': 40, 'clip': 5.0}

def source_provenance() -> dict[str, Any]:
    """Return verifiable source identities without invoking Git or writing caches."""
    source = SOURCE_PATH.read_bytes()
    abstract = ABSTRACT_PATH.read_bytes()
    source_ast = ast.parse(source.decode('utf-8-sig'), filename=str(SOURCE_PATH))
    class_ast = next((n for n in source_ast.body if isinstance(n, ast.ClassDef) and n.name == 'LSTPM'))
    return {'source_path': str(SOURCE_PATH), 'source_sha256': hashlib.sha256(source).hexdigest(), 'class_ast_sha256': hashlib.sha256(ast.dump(class_ast, include_attributes=False).encode()).hexdigest(), 'abstract_model_path': str(ABSTRACT_PATH), 'abstract_model_sha256': hashlib.sha256(abstract).hexdigest(), 'libcity_remote': 'https://github.com/w11wo/Bigscity-LibCity.git', 'libcity_commit': SOURCE_COMMIT, 'massive_steps_remote': 'https://github.com/cruiseresearchgroup/Massive-STEPS.git', 'massive_steps_commit': MASSIVE_STEPS_COMMIT, 'class_body_unchanged': True, 'import_adaptation': 'Resolve only libcity.model.abstract_model.AbstractModel from its original local file.', 'training_output': 'Canonical location count + 1 original dedicated padding class; original summed NLL loss.', 'canonical_prediction': 'Remove padding class, then renormalize log probabilities; canonical ranks are preserved.'}

@lru_cache(maxsize=1)
def load_official_class():
    abstract_ns = {'__name__': '_mccr_local_original_abstract_model', '__file__': str(ABSTRACT_PATH)}
    exec(compile(ABSTRACT_PATH.read_text(encoding='utf-8-sig'), str(ABSTRACT_PATH), 'exec'), abstract_ns)
    tree = ast.parse(SOURCE_PATH.read_text(encoding='utf-8-sig'), filename=str(SOURCE_PATH))
    removed = [node for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == 'libcity.model.abstract_model']
    if len(removed) != 1 or [alias.name for alias in removed[0].names] != ['AbstractModel']:
        raise RuntimeError('Unexpected official LSTPM import structure; refuse to rewrite model code.')
    tree.body = [node for node in tree.body if node not in removed]
    ns = {'__name__': '_mccr_local_original_lstpm', '__file__': str(SOURCE_PATH), 'AbstractModel': abstract_ns['AbstractModel']}
    exec(compile(tree, str(SOURCE_PATH), 'exec'), ns)
    return ns['LSTPM']

class LSTPMBatch(dict):
    """Minimal LibCity-compatible batch preserving every original sequence length."""

    def __init__(self, values: Mapping[str, Any], origin_lengths: Sequence[int], metadata: Sequence[dict[str, Any]]):
        super().__init__(values)
        self.origin_lengths = list(map(int, origin_lengths))
        self.metadata = list(metadata)

    def get_origin_len(self, key: str):
        if key not in ('current_loc', 'current_tim'):
            raise KeyError(key)
        return self.origin_lengths

def collate(records: Sequence[Mapping[str, Any]], device='cpu', *, loc_pad: int, tim_pad: int=48, history_policy: str='strict') -> LSTPMBatch:
    """Collate fixed-split records; never discard a query.

    history_policy='strict' raises on an empty history. The explicitly optional
    'current_prefix_only' fallback supplies only this query's already visible
    current prefix as one history session, with distance clamped to 1 km. It
    contains no target and is marked in batch.metadata for coverage reporting.
    The caller must pre-register that input policy before training/evaluation.
    """
    if not records:
        raise ValueError('Cannot collate an empty record list.')
    if history_policy not in ('strict', 'current_prefix_only'):
        raise ValueError(f'Unknown history policy: {history_policy}')
    if int(loc_pad) <= 0 or int(tim_pad) != 48:
        raise ValueError('Expected a positive canonical location count and official 48-slot time encoding.')
    lengths = []
    (current_locs, current_tims, history_locs, history_tims) = ([], [], [], [])
    (dilated, distances, targets, uids, metadata) = ([], [], [], [], [])
    for record in records:
        cur = list(map(int, record['current_loc']))
        tim = list(map(int, record['current_tim']))
        if not cur or len(cur) != len(tim):
            raise ValueError('Each query needs equally sized nonempty current_loc/current_tim.')
        hist = [list(map(int, session)) for session in record['history_loc']]
        ht = [list(map(int, session)) for session in record['history_tim']]
        dist = list(map(float, record['history_avg_distance']))
        used_fallback = False
        if not hist:
            if history_policy == 'strict':
                raise ValueError('Original LSTPM requires a history session; explicitly register a fallback policy.')
            (hist, ht, dist) = ([cur.copy()], [tim.copy()], [1.0])
            used_fallback = True
        if len(hist) != len(ht) or len(hist) != len(dist):
            raise ValueError('History location/time/distance session counts disagree.')
        if any((not session or len(session) != len(stime) for (session, stime) in zip(hist, ht))):
            raise ValueError('History sessions must be nonempty and have matching locations/times.')
        if any((not (d >= 1.0 and d < float('inf')) for d in dist)):
            raise ValueError('Official history distances must be finite and clamped to >= 1 km.')
        for seq in [cur] + hist:
            if any((poi < 0 or poi >= loc_pad for poi in seq)):
                raise ValueError('Input POI outside canonical vocabulary; no silent remapping is allowed.')
        for seq in [tim] + ht:
            if any((slot < 0 or slot >= 48 for slot in seq)):
                raise ValueError('Time slot outside official weekday/weekend x hour encoding.')
        di = list(map(int, record['dilated_rnn_input_index']))
        if len(di) != len(cur) or any((index < 0 or index > max(0, pos - 1) for (pos, index) in enumerate(di))):
            raise ValueError('Invalid official spatial dilated recurrence indices.')
        target = int(record['target'])
        if not 0 <= target < loc_pad:
            raise ValueError('Target outside canonical vocabulary.')
        lengths.append(len(cur))
        current_locs.append(cur)
        current_tims.append(tim)
        history_locs.append([torch.tensor(session, dtype=torch.long, device=device) for session in hist])
        history_tims.append([torch.tensor(session, dtype=torch.long, device=device) for session in ht])
        dilated.append(torch.tensor(di, dtype=torch.long, device=device))
        distances.append(torch.tensor(dist, dtype=torch.float32, device=device))
        targets.append(target)
        uids.append(int(record.get('uid', 0)))
        metadata.append({'query_id': record.get('query_id', record.get('sample_idx')), 'history_fallback': 'current_prefix_only' if used_fallback else None, 'history_session_count': len(hist), 'current_length': len(cur)})
    width = max(lengths)
    padded_locs = [seq + [loc_pad] * (width - len(seq)) for seq in current_locs]
    padded_tims = [seq + [tim_pad] * (width - len(seq)) for seq in current_tims]
    return LSTPMBatch({'current_loc': torch.tensor(padded_locs, dtype=torch.long, device=device), 'current_tim': torch.tensor(padded_tims, dtype=torch.long, device=device), 'history_loc': history_locs, 'history_tim': history_tims, 'dilated_rnn_input_index': dilated, 'history_avg_distance': distances, 'target': torch.tensor(targets, dtype=torch.long, device=device), 'uid': torch.tensor(uids, dtype=torch.long, device=device)}, lengths, metadata)

class LSTPMAdapter(nn.Module):
    """Wrap the unchanged source class with canonical-vocabulary prediction I/O."""

    def __init__(self, config: Mapping[str, Any] | None=None, canonical_loc_size: int | None=None, tim_sim_matrix=None, device='cpu', *, history_policy='strict'):
        super().__init__()
        cfg = dict(DEFAULT_CONFIG)
        cfg.update(dict(config or {}))
        if canonical_loc_size is None:
            canonical_loc_size = cfg.get('canonical_loc_size')
        if canonical_loc_size is None or int(canonical_loc_size) <= 0:
            raise ValueError('canonical_loc_size is required and must be positive.')
        self.canonical_loc_size = int(canonical_loc_size)
        self.loc_pad = self.canonical_loc_size
        self.history_policy = history_policy
        if history_policy not in ('strict', 'current_prefix_only'):
            raise ValueError(f'Unknown history policy: {history_policy}')
        if tim_sim_matrix is None:
            raise ValueError('Supply the training-only 48x48 time-slot POI Jaccard similarity matrix.')
        similarity = torch.as_tensor(tim_sim_matrix, dtype=torch.float64)
        if similarity.shape != (48, 48) or not torch.isfinite(similarity).all():
            raise ValueError('Time similarity matrix must be a finite 48x48 matrix.')
        if torch.any(similarity < 0) or torch.any(similarity > 1):
            raise ValueError('Time similarity must lie in [0, 1].')
        cfg['device'] = torch.device(device)
        self.config = cfg
        self.data_feature = {'loc_size': self.canonical_loc_size + 1, 'loc_pad': self.loc_pad, 'tim_size': 49, 'tim_pad': 48, 'tim_sim_matrix': similarity.tolist()}
        self.official_model = load_official_class()(cfg, self.data_feature).to(device)

    @property
    def device(self):
        return next(self.official_model.parameters()).device

    def to(self, *args, **kwargs):
        result = super().to(*args, **kwargs)
        if hasattr(self, 'official_model'):
            self.official_model.device = self.device
            self.config['device'] = self.device
        return result

    def collate(self, records):
        return collate(records, self.device, loc_pad=self.loc_pad, history_policy=self.history_policy)

    def forward(self, batch):
        return self.official_model(batch)

    def calculate_loss(self, batch):
        return self.official_model.calculate_loss(batch)

    def predict_canonical(self, batch):
        return F.log_softmax(self.forward(batch)[:, :self.canonical_loc_size], dim=1)

    def predict(self, batch):
        return self.predict_canonical(batch)

    def parameter_counts(self):
        return {'trainable': sum((p.numel() for p in self.parameters() if p.requires_grad)), 'total': sum((p.numel() for p in self.parameters())), 'canonical_output_width': self.canonical_loc_size, 'official_output_width_with_padding': self.canonical_loc_size + 1}

    def load_checkpoint(self, path: str | Path, *, strict=True):
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=True)
        state = checkpoint
        if isinstance(checkpoint, (list, tuple)):
            state = checkpoint[0]
        elif isinstance(checkpoint, Mapping):
            for key in ('model_state_dict', 'state_dict', 'model_state', 'official_state_dict'):
                if key in checkpoint:
                    state = checkpoint[key]
                    break
        if not isinstance(state, Mapping):
            raise ValueError('Unsupported checkpoint format; expected an audited state dictionary.')
        if any((str(key).startswith('official_model.') for key in state)):
            return self.load_state_dict(state, strict=strict)
        return self.official_model.load_state_dict(state, strict=strict)

def load_model(canonical_loc_size: int, tim_sim_matrix, *, config=None, device='cpu', checkpoint=None, history_policy='strict') -> LSTPMAdapter:
    model = LSTPMAdapter(config, canonical_loc_size, tim_sim_matrix, device, history_policy=history_policy)
    if checkpoint is not None:
        model.load_checkpoint(checkpoint, strict=True)
    return model
