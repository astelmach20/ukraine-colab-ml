"""UNLP 2025 Shared Task dataset downloader, loader, stratified splitter, and span aligner.

Official repository: https://github.com/unlp-workshop/unlp-2025-shared-task
  - data/techniques_classification/train.parquet  (3,822 posts; uk=2,147, ru=1,675)
  - data/techniques_classification/test.csv       (5,735 posts: 1,911 Public + 3,824 Private)
  - data/techniques_classification/solution.csv   (10 binary columns + Usage)
  - data/span_detection/solution.csv              (trigger_words char spans + Usage)
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from metrics import (
    NUM_TECHNIQUES,
    TECHNIQUE_LABELS,
    TECHNIQUE_TO_IDX,
    clean_and_snap_spans,
    merge_char_spans,
    parse_spans,
)

GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/unlp-workshop/unlp-2025-shared-task/main/data"
)

DATASET_FILES = {
    "train.parquet": f"{GITHUB_RAW_BASE}/techniques_classification/train.parquet",
    "test.csv": f"{GITHUB_RAW_BASE}/techniques_classification/test.csv",
    "tc_solution.csv": f"{GITHUB_RAW_BASE}/techniques_classification/solution.csv",
    "sd_solution.csv": f"{GITHUB_RAW_BASE}/span_detection/solution.csv",
    "techniques-en.md": f"{GITHUB_RAW_BASE}/techniques-en.md",
}

# BIO label IDs for span tagging
BIO_O = 0
BIO_B = 1
BIO_I = 2


def ensure_unlp_data(data_dir: str | Path = "/content/data/unlp2025") -> Path:
    """Download official UNLP 2025 shared task files if not already cached locally."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for fname, url in DATASET_FILES.items():
        dest = root / fname
        if dest.exists() and dest.stat().st_size > 0:
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "unlp2025-pipeline/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dest.write_bytes(resp.read())
    return root


def _techniques_to_multihot(tech_val: Any) -> np.ndarray:
    vec = np.zeros(NUM_TECHNIQUES, dtype=np.float32)
    if tech_val is None:
        return vec
    if isinstance(tech_val, np.ndarray):
        items = tech_val.tolist()
    elif isinstance(tech_val, (list, tuple, set)):
        items = list(tech_val)
    else:
        return vec
    for t in items:
        idx = TECHNIQUE_TO_IDX.get(str(t).strip())
        if idx is not None:
            vec[idx] = 1.0
    return vec


def load_unlp_train(data_dir: str | Path = "/content/data/unlp2025") -> list[dict[str, Any]]:
    """Load the 3,822 training posts with unified technique vectors and char spans."""
    root = ensure_unlp_data(data_dir)
    df = pd.read_parquet(root / "train.parquet")
    records: list[dict[str, Any]] = []
    for row in df.to_dict("records"):
        labels = _techniques_to_multihot(row.get("techniques"))
        spans = parse_spans(row.get("trigger_words"))
        records.append(
            {
                "id": str(row["id"]),
                "content": str(row["content"]),
                "lang": str(row.get("lang", "unknown")),
                "manipulative": int(bool(row.get("manipulative", labels.sum() > 0 or len(spans) > 0))),
                "labels": labels,
                "spans": spans,
            }
        )
    return records


def load_unlp_test(
    data_dir: str | Path = "/content/data/unlp2025",
    usage: str = "all",
) -> list[dict[str, Any]]:
    """Load official test posts + ground truth (`usage`: 'all', 'Public', or 'Private')."""
    root = ensure_unlp_data(data_dir)
    test_df = pd.read_csv(root / "test.csv")
    tc_sol = pd.read_csv(root / "tc_solution.csv")
    sd_sol = pd.read_csv(root / "sd_solution.csv")

    merged = test_df.merge(tc_sol, on="id", how="inner").merge(
        sd_sol[["id", "trigger_words"]], on="id", how="inner"
    )
    if usage.lower() != "all":
        merged = merged[merged["Usage"].str.lower() == usage.lower()].reset_index(drop=True)

    records: list[dict[str, Any]] = []
    for row in merged.to_dict("records"):
        labels = np.array([float(row[c]) for c in TECHNIQUE_LABELS], dtype=np.float32)
        spans = parse_spans(row.get("trigger_words"))
        records.append(
            {
                "id": str(row["id"]),
                "content": str(row["content"]),
                "usage": str(row["Usage"]),
                "manipulative": int(labels.sum() > 0 or len(spans) > 0),
                "labels": labels,
                "spans": spans,
            }
        )
    return records


def multilabel_stratified_kfold(
    label_matrix: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Pure-NumPy iterative multi-label stratified K-fold (Sechidis et al. 2011).

    Preserves rare technique ratios (`straw_man`, `bandwagon`, `whataboutism`)
    and non-manipulative post ratio across folds. Returns `fold_ids` of shape `(N,)`.
    """
    rng = np.random.default_rng(seed)
    n_samples, n_labels = label_matrix.shape
    # Append explicit "no-manipulation" indicator column so clean posts are also stratified
    no_manip = (label_matrix.sum(axis=1, keepdims=True) == 0).astype(np.float32)
    y = np.concatenate([label_matrix, no_manip], axis=1)

    desired_total = np.full(n_splits, n_samples / n_splits, dtype=np.float64)
    desired_per_label = np.outer(np.ones(n_splits), y.sum(axis=0) / n_splits)

    folds = np.full(n_samples, -1, dtype=np.int32)
    unassigned = np.ones(n_samples, dtype=bool)

    while np.any(unassigned):
        rem_counts = y[unassigned].sum(axis=0)
        pos_labels = np.where(rem_counts > 0)[0]
        if len(pos_labels) == 0:
            break
        min_count = rem_counts[pos_labels].min()
        rarest_candidates = pos_labels[rem_counts[pos_labels] == min_count]
        chosen_label = int(rng.choice(rarest_candidates))

        sample_idxs = np.where(unassigned & (y[:, chosen_label] > 0))[0]
        rng.shuffle(sample_idxs)
        for s_idx in sample_idxs:
            if not unassigned[s_idx]:
                continue
            # Pick fold with largest remaining desire for chosen_label; break ties by remaining total capacity
            desires = desired_per_label[:, chosen_label]
            max_desire = desires.max()
            best_folds = np.where(np.isclose(desires, max_desire))[0]
            if len(best_folds) > 1:
                caps = desired_total[best_folds]
                best_folds = best_folds[np.isclose(caps, caps.max())]
            f = int(rng.choice(best_folds))
            folds[s_idx] = f
            unassigned[s_idx] = False
            desired_total[f] -= 1.0
            desired_per_label[f] -= y[s_idx]

    return folds


# ── Character-Span <-> Token Alignment ──────────────────────────────────────


def spans_to_token_labels(
    offset_mapping: Sequence[tuple[int, int]],
    char_spans: Sequence[tuple[int, int]],
) -> tuple[list[int], list[int]]:
    """Map character spans `[(start, end), ...]` onto fast-tokenizer offset mappings.

    Returns `(bio_labels, binary_labels)` where special/padding tokens `(0, 0)` get `-100`.
    """
    merged = merge_char_spans(char_spans, max_gap=0)
    bio_labels: list[int] = []
    bin_labels: list[int] = []
    prev_span_idx = -1

    for tok_start, tok_end in offset_mapping:
        if tok_end <= tok_start:
            bio_labels.append(-100)
            bin_labels.append(-100)
            prev_span_idx = -1
            continue

        matched_span_idx = -1
        for s_idx, (sa, sb) in enumerate(merged):
            # Token overlaps span if intersection > 0
            if min(tok_end, sb) > max(tok_start, sa):
                matched_span_idx = s_idx
                break

        if matched_span_idx == -1:
            bio_labels.append(BIO_O)
            bin_labels.append(0)
            prev_span_idx = -1
        else:
            bin_labels.append(1)
            if matched_span_idx != prev_span_idx:
                bio_labels.append(BIO_B)
            else:
                bio_labels.append(BIO_I)
            prev_span_idx = matched_span_idx

    return bio_labels, bin_labels


def token_probs_to_char_spans(
    text: str,
    offset_mapping: Sequence[tuple[int, int]],
    token_manip_probs: Sequence[float],
    threshold: float = 0.5,
    bio_b_probs: Optional[Sequence[float]] = None,
    max_gap: int = 2,
    min_len: int = 2,
    snap_words: bool = True,
) -> list[tuple[int, int]]:
    """Decode per-token manipulation probabilities back to cleaned `(start, end)` char spans."""
    raw_spans: list[tuple[int, int]] = []
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None

    for idx, ((ts, te), prob) in enumerate(zip(offset_mapping, token_manip_probs)):
        if te <= ts:
            if cur_start is not None and cur_end is not None:
                raw_spans.append((cur_start, cur_end))
                cur_start = cur_end = None
            continue

        is_pos = float(prob) >= threshold
        starts_new = (
            bio_b_probs is not None
            and cur_start is not None
            and float(bio_b_probs[idx]) > 0.5
            and (ts - (cur_end or ts)) > max_gap
        )
        if is_pos:
            if cur_start is None or starts_new:
                if cur_start is not None and cur_end is not None:
                    raw_spans.append((cur_start, cur_end))
                cur_start, cur_end = int(ts), int(te)
            else:
                cur_end = max(int(cur_end or te), int(te))
        else:
            if cur_start is not None and cur_end is not None:
                raw_spans.append((cur_start, cur_end))
                cur_start = cur_end = None

    if cur_start is not None and cur_end is not None:
        raw_spans.append((cur_start, cur_end))

    return clean_and_snap_spans(
        text, raw_spans, max_gap=max_gap, min_len=min_len, snap_words=snap_words
    )
