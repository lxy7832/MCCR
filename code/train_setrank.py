"""Run the SetRank MCCR K=20 adapter on the frozen DLCM cache only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from poi_core.setrank import SetRank


CITIES = ("melbourne", "sydney", "palembang", "tokyo", "tangerang", "nyc")
SEEDS = (1, 2, 42, 7, 11)
RANKER_SEED = 20260829
MAIN5 = ("melbourne", "sydney", "palembang", "tokyo", "tangerang")


def target_positions(candidates: np.ndarray, labels: np.ndarray):
    matches = candidates == labels[:, None]
    counts = matches.sum(axis=1)
    if np.any(counts > 1):
        raise AssertionError("duplicate target candidate in frozen Top-20")
    covered = counts == 1
    positions = np.zeros(len(labels), dtype=np.int64)
    positions[covered] = matches[covered].argmax(axis=1)
    return positions, covered


def scale_features(raw: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    if raw.ndim != 3 or raw.shape[1:] != (20, 16):
        raise ValueError(f"expected cached [Q,20,16], got {raw.shape}")
    scaled = scaler.transform(raw.reshape(-1, 16)).reshape(raw.shape).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise FloatingPointError("non-finite standardized cached features")
    return scaled


def state_sha256(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def evaluate_loss(model, features, positions, covered, device, batch_size):
    indices = np.flatnonzero(covered)
    if not len(indices):
        raise RuntimeError("validation has no positive in frozen Top-20")
    model.eval()
    total = 0.0
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            x = torch.as_tensor(features[idx], device=device)
            y = torch.as_tensor(positions[idx], device=device)
            total += float(F.cross_entropy(model(x), y, reduction="sum").item())
    return total / len(indices)


def infer(model, features, device, batch_size):
    model.eval()
    output = []
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x = torch.as_tensor(features[start:start + batch_size], device=device)
            output.append(model(x).float().cpu().numpy())
    torch.cuda.synchronize(device)
    return np.concatenate(output, axis=0), time.perf_counter() - started


def rerank(base_order, candidates, scores):
    final = np.asarray(base_order).copy()
    candidate_rank = np.argsort(-scores, axis=1, kind="stable")
    final[:, :20] = np.take_along_axis(candidates, candidate_rank, axis=1)
    return final


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_torch_save(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def load_metrics(project_root: Path):
    from poi_core.metrics import metrics_from_order
    return metrics_from_order


def load_cache(cache_file: Path):
    with np.load(cache_file, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    for split in ("train", "valid", "test"):
        for suffix in ("features", "candidates", "labels", "sample_id"):
            key = f"{split}_{suffix}"
            if key not in data:
                raise KeyError(f"missing key {key} in {cache_file}")
    if "test_base_order" not in data:
        raise KeyError(f"missing test_base_order in {cache_file}")
    return data


def run_one(args, city, seed, device, metrics_from_order):
    cache_file = args.cache_dir / f"{city}_seed{seed}_K20.npz"
    data = load_cache(cache_file)
    train_raw = np.asarray(data["train_features"], dtype=np.float32)
    val_raw = np.asarray(data["valid_features"], dtype=np.float32)
    test_raw = np.asarray(data["test_features"], dtype=np.float32)
    train_c = np.asarray(data["train_candidates"], dtype=np.int64)
    val_c = np.asarray(data["valid_candidates"], dtype=np.int64)
    test_c = np.asarray(data["test_candidates"], dtype=np.int64)
    train_y = np.asarray(data["train_labels"], dtype=np.int64)
    val_y = np.asarray(data["valid_labels"], dtype=np.int64)
    test_y = np.asarray(data["test_labels"], dtype=np.int64)
    base_order = np.asarray(data["test_base_order"], dtype=np.int32)
    if not np.array_equal(base_order[:, :20], test_c):
        raise AssertionError(f"test Top-20 candidates do not match frozen full order: {city}/{seed}")
    for split, candidate in (("train", train_c), ("valid", val_c), ("test", test_c)):
        if candidate.shape[1] != 20 or any(len(np.unique(row)) != 20 for row in candidate):
            raise AssertionError(f"candidate duplicates or K mismatch in {split}: {city}/{seed}")
    train_pos, train_cov = target_positions(train_c, train_y)
    val_pos, val_cov = target_positions(val_c, val_y)
    test_pos, test_cov = target_positions(test_c, test_y)
    if not train_cov.any() or not val_cov.any():
        raise RuntimeError(f"no covered positive query in train/valid for {city}/{seed}")

    scaler = StandardScaler().fit(train_raw[train_cov].reshape(-1, 16))
    train_x = scale_features(train_raw, scaler)
    val_x = scale_features(val_raw, scaler)
    test_x = scale_features(test_raw, scaler)

    run_seed = RANKER_SEED + CITIES.index(city) * 1000 + int(seed)
    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    model = SetRank(
        input_dim=16, hidden=args.hidden, heads=args.heads, blocks=args.blocks,
        num_induced=args.num_induced, gaussian_kernels=args.gaussian_kernels,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_idx = np.flatnonzero(train_cov)
    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    stale = 0
    epochs = []
    started = time.perf_counter()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        order = np.random.permutation(train_idx)
        train_total = 0.0
        train_count = 0
        for start in range(0, len(order), args.batch_size):
            idx = order[start:start + args.batch_size]
            x = torch.as_tensor(train_x[idx], device=device)
            y = torch.as_tensor(train_pos[idx], device=device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss {city}/{seed}/{epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_gradient_norm)
            optimizer.step()
            train_total += float(loss.detach()) * len(idx)
            train_count += len(idx)
        train_loss = train_total / max(train_count, 1)
        val_loss = evaluate_loss(model, val_x, val_pos, val_cov, device, args.batch_size)
        epochs.append({"epoch": epoch, "train_cross_entropy": train_loss,
                       "validation_cross_entropy": val_loss,
                       "learning_rate": optimizer.param_groups[0]["lr"]})
        if val_loss < best_loss - args.min_delta:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone()
                          for name, tensor in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        print(f"SETRANK_EPOCH city={city} seed={seed} epoch={epoch} train_ce={train_loss:.6f} "
              f"val_ce={val_loss:.6f} best={best_loss:.6f}", flush=True)
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError(f"no validation checkpoint selected for {city}/{seed}")
    model.load_state_dict(best_state)
    scores, inference_seconds = infer(model, test_x, device, args.batch_size)
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"non-finite test scores for {city}/{seed}")
    probs = torch.softmax(torch.as_tensor(scores), dim=1).numpy().astype(np.float32)
    final_order = rerank(base_order, test_c, scores)
    if not np.array_equal(final_order[:, 20:], base_order[:, 20:]):
        raise AssertionError("reranking modified frozen tail outside Top-20")
    if any(len(np.unique(row)) != row.size for row in final_order):
        raise AssertionError("duplicate query item in full ranking")
    base_metrics = metrics_from_order(base_order, test_y)
    setrank_metrics = metrics_from_order(final_order, test_y)
    elapsed = time.perf_counter() - started

    root = args.out_dir / ("smoke" if args.smoke else "formal")
    prefix = "smoke_" if args.smoke else ""
    pred_path = root / "predictions" / f"{city}_seed{seed}.npz"
    _atomic_npz(
        pred_path,
        sample_id=np.asarray(data["test_sample_id"]),
        labels=test_y,
        target_positions=test_pos,
        covered=test_cov,
        candidate_ids=test_c,
        candidate_scores=scores.astype(np.float32),
        candidate_probabilities=probs,
        base_top20=base_order[:, :20],
        reranked_top20=final_order[:, :20],
        base_full_ranking=base_order,
        final_full_ranking=final_order,
    )
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    state_hash = state_sha256(best_state)
    checkpoint = {
        "model_state_dict": best_state,
        "scaler_mean": scaler.mean_.astype(np.float64),
        "scaler_scale": scaler.scale_.astype(np.float64),
        "scaler_var": scaler.var_.astype(np.float64),
        "scaler_n_samples_seen": np.asarray(scaler.n_samples_seen_),
        "city": city, "seed": int(seed), "run_seed": int(run_seed),
        "best_epoch": int(best_epoch), "best_validation_cross_entropy": float(best_loss),
        "hyperparameters": vars(args), "state_dict_sha256": state_hash,
        "source": "pl8787/SetRank official TensorFlow architecture; PyTorch adaptation",
        "input_protocol": "cached MCCR K20 16D features; StandardScaler fit covered TRAIN rows",
        "loss_adaptation": "single-positive listwise softmax cross-entropy, equivalent to SetRank Attrank with one-hot relevance",
    }
    ckpt_path = root / "checkpoints" / city / f"{prefix}seed{seed}_setrank.pt"
    _atomic_torch_save(checkpoint, ckpt_path)
    epoch_path = root / "logs" / f"{prefix}{city}_seed{seed}_epochs.csv"
    epoch_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(epochs).to_csv(epoch_path, index=False)

    row = {
        "city": city, "split_group": "NYC_external" if city == "nyc" else "Main5",
        "seed": int(seed), "train_queries": len(train_y), "train_covered": int(train_cov.sum()),
        "train_coverage": float(train_cov.mean()), "valid_queries": len(val_y),
        "valid_covered": int(val_cov.sum()), "valid_coverage": float(val_cov.mean()),
        "test_queries": len(test_y), "test_covered": int(test_cov.sum()),
        "test_coverage": float(test_cov.mean()), "best_epoch": int(best_epoch),
        "best_validation_cross_entropy": float(best_loss), "parameter_count": int(param_count),
        "state_dict_sha256": state_hash, "inference_seconds": float(inference_seconds),
        "inference_ms_per_query": float(inference_seconds * 1000 / max(len(test_y), 1)),
        "inference_queries_per_second": float(len(test_y) / max(inference_seconds, 1e-12)),
        "wall_seconds": float(elapsed), "device": str(device),
        "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "torch_version": torch.__version__, "sklearn_version": sklearn.__version__,
        "prediction_file": str(pred_path), "checkpoint_file": str(ckpt_path),
    }
    row.update({f"Base_{key}": value for key, value in base_metrics.items()})
    row.update({f"SetRank_{key}": value for key, value in setrank_metrics.items()})
    results_path = root / "results" / ("smoke_results.csv" if args.smoke else "seed_results.csv")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    one = pd.DataFrame([row])
    one.to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
    print(f"SETRANK_DONE city={city} seed={seed} best_epoch={best_epoch} val_ce={best_loss:.6f} "
          f"R1={setrank_metrics['Recall@1']:.8f} params={param_count} state={state_hash} "
          f"pred={pred_path}", flush=True)
    return row


def environment_record(args, project_root):
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    try:
        uname = platform.uname()._asdict()
    except Exception:
        uname = {}
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
        "cuda_visible_devices_physical": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "visible_device_count": torch.cuda.device_count(),
        "gpu_name": props.name if props else None,
        "gpu_total_memory_bytes": props.total_memory if props else None,
        "device": args.device, "batch_size": args.batch_size, "num_workers": 0,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "uname": uname, "project_root": str(project_root),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--cities", nargs="+", default=list(CITIES), choices=CITIES)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-gradient-norm", type=float, default=5.0)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--num-induced", type=int, default=20)
    parser.add_argument("--gaussian-kernels", type=int, default=100)
    parser.add_argument("--dropout", type=float, default=0.0)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parent
    if args.cache_dir is None or args.out_dir is None:
        parser.error('--cache-dir and --out-dir are required')
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required')
    physical = {os.environ.get('CUDA_VISIBLE_DEVICES', 'configured-runtime')}
    if args.smoke and (len(args.cities) != 1 or len(args.seeds) != 1):
        raise ValueError("smoke requires exactly one city × seed")
    device = torch.device(args.device)
    cache_dir = args.cache_dir.resolve()
    project_root = Path(__file__).resolve().parent
    metrics_from_order = load_metrics(project_root)
    root = args.out_dir / ("smoke" if args.smoke else "formal")
    root.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "project_root": str(project_root),
           "cache_dir": str(cache_dir), "physical_gpu": next(iter(physical)),
           "architecture": "pl8787/SetRank official Istella path (PyTorch adaptation)",
           "loss": "single-positive listwise softmax cross-entropy",
           "optimizer": "Adam", "learning_rate_source": "official train_transformer_istella.sh (0.0005)",
           "training_budget_source": "DLCM unified protocol: max_epochs=30, patience=5, batch_size=256"}
    (root / "run_config.json").write_text(json.dumps(cfg, default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (root / "environment.json").write_text(json.dumps(environment_record(args, project_root), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result_path = root / "results" / ("smoke_results.csv" if args.smoke else "seed_results.csv")
    completed = set()
    if result_path.is_file():
        previous = pd.read_csv(result_path)
        completed = {(str(row.city), int(row.seed)) for row in previous.itertuples(index=False)}
    todo = [(c, s) for c in args.cities for s in args.seeds if (c, int(s)) not in completed]
    for city, seed in todo:
        run_one(args, city, seed, device, metrics_from_order)
    if not todo:
        print("SETRANK_ALL_REQUESTED_RUNS_ALREADY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()

