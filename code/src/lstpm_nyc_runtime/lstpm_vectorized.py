"""Research implementation."""
from __future__ import annotations
import argparse
import copy
import json
import types
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

def vectorized_forward(model, batch):
    current_loc = batch['current_loc']
    device = current_loc.device
    origin_len = list(map(int, batch.get_origin_len('current_loc')))
    lengths = torch.as_tensor(origin_len, device=device, dtype=torch.long)
    (batch_size, sequence_width) = current_loc.shape
    items = model.loc_emb(current_loc)
    packed = pack_padded_sequence(items.transpose(0, 1), origin_len, enforce_sorted=False)
    h0 = items.new_zeros((1, batch_size, model.hidden_size))
    (current_out, _) = model.lstmcell(packed, (h0, h0.clone()))
    (current_out, _) = pad_packed_sequence(current_out, batch_first=True, total_length=sequence_width)
    q_index = torch.arange(batch_size, device=device)
    last_current = current_out[q_index, lengths - 1]
    current_mask = torch.arange(sequence_width, device=device)[None, :] < lengths[:, None]
    current_mean = (current_out * current_mask[..., None]).sum(1) / lengths[:, None].to(items.dtype)
    parent = pad_sequence(batch['dilated_rnn_input_index'], batch_first=True, padding_value=0)
    (hs, cs) = ([], [])
    zeros = items.new_zeros((batch_size, model.hidden_size))
    for t in range(sequence_width):
        if t == 0:
            (h, c) = model.dilated_rnn(items[:, t], (zeros, zeros.clone()))
        else:
            parent_h = torch.stack(hs, dim=1)[q_index, parent[:, t]]
            parent_c = torch.stack(cs, dim=1)[q_index, parent[:, t]]
            (h, c) = model.dilated_rnn(items[:, t], (parent_h, parent_c))
        hs.append(h)
        cs.append(c)
    dilated_last = torch.stack(hs, dim=1)[q_index, lengths - 1]
    histories = batch['history_loc']
    history_times = batch['history_tim']
    session_counts = [len(sessions) for sessions in histories]
    if not session_counts or min(session_counts) == 0:
        raise ValueError('Original LSTPM requires a nonempty history; collate must apply the registered policy.')
    max_sessions = max(session_counts)
    flat_histories = [torch.cat(sessions) for sessions in histories]
    flat_times = [torch.cat(sessions) for sessions in history_times]
    hist_lengths = [sequence.numel() for sequence in flat_histories]
    hist_loc_padded = pad_sequence(flat_histories, batch_first=True, padding_value=model.loc_emb.padding_idx)
    hist_emb = model.loc_emb(hist_loc_padded)
    hist_packed = pack_padded_sequence(hist_emb.transpose(0, 1), hist_lengths, enforce_sorted=False)
    hist_h0 = items.new_zeros((1, batch_size, model.hidden_size))
    (hist_out, _) = model.lstmcell_history(hist_packed, (hist_h0, hist_h0.clone()))
    (hist_out, _) = pad_packed_sequence(hist_out, batch_first=True)
    (segment_ids, step_queries, step_offsets) = ([], [], [])
    for (q, sessions) in enumerate(histories):
        offset = 0
        for (session, sequence) in enumerate(sessions):
            size = sequence.numel()
            segment_ids.extend([q * max_sessions + session] * size)
            step_queries.extend([q] * size)
            step_offsets.extend(range(offset, offset + size))
            offset += size
    segment_ids = torch.tensor(segment_ids, dtype=torch.long, device=device)
    step_queries = torch.tensor(step_queries, dtype=torch.long, device=device)
    step_offsets = torch.tensor(step_offsets, dtype=torch.long, device=device)
    step_times = torch.cat(flat_times)
    last_tim = batch['current_tim'][q_index, lengths - 1]
    sim = torch.as_tensor(model.tim_sim_matrix, dtype=items.dtype, device=device)
    weights = torch.exp(sim[last_tim[step_queries], step_times])
    denominator = items.new_zeros(batch_size * max_sessions).scatter_add(0, segment_ids, weights)
    weighted_steps = hist_out[step_queries, step_offsets] * weights[:, None]
    session_represent = items.new_zeros((batch_size * max_sessions, model.hidden_size)).index_add(0, segment_ids, weighted_steps)
    session_represent = session_represent / denominator.clamp_min(torch.finfo(items.dtype).tiny)[:, None]
    session_represent = session_represent.view(batch_size, max_sessions, model.hidden_size)
    valid_session = torch.arange(max_sessions, device=device)[None, :] < torch.as_tensor(session_counts, device=device)[:, None]
    first_similarity = torch.bmm(session_represent, current_mean[..., None]).squeeze(2).masked_fill(~valid_session, -torch.inf)
    first_weights = F.softmax(first_similarity, dim=1)
    first_context = torch.bmm(first_weights[:, None, :], session_represent).squeeze(1)
    out_y_current = torch.selu(model.linear1(first_context))
    layer2_current = 0.5 * out_y_current + 0.5 * last_current
    distances = pad_sequence(batch['history_avg_distance'], batch_first=True, padding_value=1.0)
    layer2_similarity = (torch.bmm(session_represent, layer2_current[..., None]).squeeze(2) * 1.0 / distances).masked_fill(~valid_session, -torch.inf)
    layer2_weights = F.softmax(layer2_similarity, dim=1)
    history_summary = torch.selu(torch.bmm(layer2_weights[:, None, :], session_represent).squeeze(1))
    short_summary = (F.selu(last_current) + F.selu(dilated_last)) * 0.5
    output_ln = model.linear(torch.cat([history_summary, short_summary], dim=1))
    return F.log_softmax(output_ln, dim=1)

def enable_vectorized(adapter_or_official):
    official = getattr(adapter_or_official, 'official_model', adapter_or_official)
    if not hasattr(official, '_original_forward'):
        official._original_forward = official.forward
        official.forward = types.MethodType(vectorized_forward, official)
    return adapter_or_official

def disable_vectorized(adapter_or_official):
    official = getattr(adapter_or_official, 'official_model', adapter_or_official)
    if hasattr(official, '_original_forward'):
        official.forward = official._original_forward
        del official._original_forward
    return adapter_or_official
