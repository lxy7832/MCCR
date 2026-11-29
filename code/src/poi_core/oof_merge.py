"""Validate and combine three newly generated held-out prediction shards."""

from pathlib import Path

import numpy as np
import pandas as pd


def merge_oof(assignment: pd.DataFrame, shards: list[Path], output: Path) -> None:
    """Bind predictions to the formal query, label and fold assignment."""
    expected = assignment.set_index("sample_id", verify_integrity=True).sort_index()
    if len(shards) != 3 or set(expected["fold_id"]) != {0, 1, 2}:
        raise ValueError("A complete three-fold assignment and three shards are required")

    frames = []
    for fold, shard in enumerate(shards):
        assigned = expected.loc[expected["fold_id"] == fold]
        with np.load(shard, allow_pickle=False) as data:
            ids = data["sample_id"]
            labels = data["labels"]
            probabilities = data["probabilities"]
            if ids.ndim != 1 or labels.shape != ids.shape or not len(ids):
                raise ValueError(f"Fold {fold}: invalid query or label shape")
            if not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(labels.dtype, np.integer):
                raise ValueError(f"Fold {fold}: query IDs and labels must be integers")
            order = np.argsort(ids, kind="stable")
            if not np.array_equal(ids[order], assigned.index.to_numpy()):
                raise ValueError(f"Fold {fold}: missing, extra, duplicate or wrong-fold query IDs")
            if not np.array_equal(labels[order], assigned["label"].to_numpy()):
                raise ValueError(f"Fold {fold}: label mismatch")
            if (
                probabilities.ndim != 2
                or probabilities.shape[0] != len(ids)
                or np.any(labels < 0)
                or np.any(labels >= probabilities.shape[1])
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
            ):
                raise ValueError(f"Fold {fold}: invalid probabilities or label space")
            frames.append((ids[order], probabilities[order]))

    ids = np.concatenate([item[0] for item in frames])
    probabilities = np.concatenate([item[1] for item in frames], axis=0)
    order = np.argsort(ids, kind="stable")
    np.savez_compressed(
        output,
        sample_id=ids[order],
        labels=expected["label"].to_numpy(),
        fold_id=expected["fold_id"].to_numpy(),
        probabilities=probabilities[order],
    )
