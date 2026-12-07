"""Official UNLP 2025 Shared Task evaluation metrics and threshold optimizers.

Tracks & Official Metrics (verified against UNLP 2025 overview paper, ACL 2025):
  - Subtask 1 (Technique Classification): Macro-F1 across 10 binary technique labels
      #1 GA: 0.49439 | #2 MolodiAmbitni: 0.46952 | #3 CVisBetter_SEU: 0.45519
  - Subtask 2 (Span Identification): Token/Char-level F1 on `trigger_words` spans
      #1 GA: 0.64058 | #2 CVisBetter_SEU: 0.60456 | #3 MolodiAmbitni: 0.60001
"""

from __future__ import annotations

import ast
import re
from typing import Any, Sequence

import numpy as np

# Exact canonical order matching `data/techniques_classification/solution.csv`
TECHNIQUE_LABELS: list[str] = [
    "straw_man",
    "appeal_to_fear",
    "fud",
    "bandwagon",
    "whataboutism",
    "loaded_language",
    "glittering_generalities",
    "euphoria",
    "cherry_picking",
    "cliche",
]
TECHNIQUE_TO_IDX: dict[str, int] = {lbl: i for i, lbl in enumerate(TECHNIQUE_LABELS)}
NUM_TECHNIQUES = len(TECHNIQUE_LABELS)

UNLP_LEADERBOARD_REF = {
    "subtask1_macro_f1": [
        ("1. GA (Gemma 2-27B ensemble)", 0.49439),
        ("2. MolodiAmbitni (Gemma 2-2B LoRA + CatBoost)", 0.46952),
        ("3. CVisBetter_SEU (XLM-R-large)", 0.45519),
        ("4. OpenBabylon", 0.45265),
        ("5. KCRL", 0.43518),
    ],
    "subtask2_span_f1": [
        ("1. GA (Gemma 2-27B MLM bidirectional encoder)", 0.64058),
        ("2. CVisBetter_SEU (XLM-R-large)", 0.60456),
        ("3. MolodiAmbitni (XLM-R-large)", 0.60001),
        ("4. OpenBabylon", 0.59096),
        ("5. KCRL", 0.58434),
    ],
}

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def parse_spans(raw: Any) -> list[tuple[int, int]]:
    """Parse trigger_words from parquet numpy arrays, Python lists, or CSV strings."""
    if raw is None:
        return []
    if isinstance(raw, float) and np.isnan(raw):
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s.lower() in ("nan", "none", "[]"):
            return []
        try:
            parsed = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return []
    elif isinstance(raw, np.ndarray):
        parsed = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        parsed = raw
    else:
        return []

    spans: list[tuple[int, int]] = []
    for item in parsed:
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (list, tuple)) and len(item) == 2:
            a, b = int(item[0]), int(item[1])
            if b > a and a >= 0:
                spans.append((a, b))
    return merge_char_spans(spans, max_gap=0)


def merge_char_spans(
    spans: Sequence[tuple[int, int]],
    max_gap: int = 0,
) -> list[tuple[int, int]]:
    """Sort and merge overlapping or close character spans `[start, end)`."""
    valid = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        prev_a, prev_b = merged[-1]
        if a <= prev_b + max_gap:
            merged[-1] = (prev_a, max(prev_b, b))
        else:
            merged.append((a, b))
    return merged


def clean_and_snap_spans(
    text: str,
    spans: Sequence[tuple[int, int]],
    max_gap: int = 2,
    min_len: int = 2,
    snap_words: bool = True,
) -> list[tuple[int, int]]:
    """Clean predicted character spans: merge small gaps, trim whitespace, snap word edges."""
    n = len(text)
    merged = merge_char_spans(spans, max_gap=max_gap)
    cleaned: list[tuple[int, int]] = []
    for a, b in merged:
        a = max(0, min(n, a))
        b = max(0, min(n, b))
        # Trim outer whitespace
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if snap_words and a < b:
            # Expand slightly if cut mid-word (alphanumeric on both sides)
            while a > 0 and text[a].isalnum() and text[a - 1].isalnum():
                a -= 1
            while b < n and text[b - 1].isalnum() and text[b].isalnum():
                b += 1
        if b - a >= min_len:
            cleaned.append((a, b))
    return merge_char_spans(cleaned, max_gap=0)


# ── Subtask 1: Multi-label Technique Classification Metrics ───────────────────


def _binary_prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Sequence[float] | np.ndarray | float = 0.5,
) -> dict[str, Any]:
    """Compute official Macro-F1, Micro-F1, and per-class F1 across the 10 techniques."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if np.isscalar(thresholds):
        thr = np.full(y_true.shape[1], float(thresholds))
    else:
        thr = np.asarray(thresholds, dtype=np.float64)
    y_pred = (y_prob >= thr[None, :]).astype(np.int32)

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for j, name in enumerate(TECHNIQUE_LABELS):
        p, r, f1 = _binary_prf(y_true[:, j], y_pred[:, j])
        f1s.append(f1)
        per_class[name] = {
            "f1": float(f1),
            "precision": float(p),
            "recall": float(r),
            "support": int(y_true[:, j].sum()),
            "predicted_pos": int(y_pred[:, j].sum()),
            "threshold": float(thr[j]),
        }

    micro_p, micro_r, micro_f1 = _binary_prf(y_true.ravel(), y_pred.ravel())
    return {
        "macro_f1": float(np.mean(f1s)),
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "per_class": per_class,
        "thresholds": [float(x) for x in thr],
    }


def optimize_class_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_thr: float = 0.10,
    max_thr: float = 0.85,
    step: float = 0.01,
    shrinkage: float = 0.15,
) -> tuple[np.ndarray, float]:
    """Grid-search per-class thresholds on OOF/dev to maximize Macro-F1.

    Uses mild shrinkage toward the base threshold (0.45) to reduce variance on
    very rare classes (`straw_man`, `bandwagon`, `whataboutism` ~3.6-4.1%).
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    grid = np.arange(min_thr, max_thr + 1e-9, step)
    best_thrs = np.full(y_true.shape[1], 0.5, dtype=np.float64)

    for j in range(y_true.shape[1]):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        best_f1 = -1.0
        best_t = 0.5
        for t in grid:
            _, _, f1 = _binary_prf(yt, (yp >= t).astype(np.int32))
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        # Mild shrinkage prevents extreme thresholds on tiny support
        best_thrs[j] = (1.0 - shrinkage) * best_t + shrinkage * 0.45

    tuned_macro = compute_classification_metrics(y_true, y_prob, best_thrs)["macro_f1"]
    return best_thrs, float(tuned_macro)


# ── Subtask 2: Span Identification Metrics ──────────────────────────────────


def _span_char_set(spans: Sequence[tuple[int, int]]) -> set[int]:
    chars: set[int] = set()
    for a, b in spans:
        if b > a:
            chars.update(range(int(a), int(b)))
    return chars


def compute_char_span_f1(
    gt_spans_list: Sequence[Sequence[tuple[int, int]]],
    pred_spans_list: Sequence[Sequence[tuple[int, int]]],
) -> dict[str, float]:
    """Official Kaggle `woters/f1-token` metric over character index sets (micro TP/FP/FN).

    Note: Kaggle's `data/span_detection/solution.csv` contains only `(id, trigger_words, Usage)`
    without text, so character-index set overlap is exact and tokenizer-independent.
    """
    tp = fp = fn = 0
    for gt_s, pr_s in zip(gt_spans_list, pred_spans_list):
        gt_set = _span_char_set(gt_s)
        pr_set = _span_char_set(pr_s)
        inter = len(gt_set & pr_set)
        tp += inter
        fp += len(pr_set) - inter
        fn += len(gt_set) - inter

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "char_span_f1": float(f1),
        "char_span_precision": float(prec),
        "char_span_recall": float(rec),
        "char_tp": int(tp),
        "char_fp": int(fp),
        "char_fn": int(fn),
    }


def compute_word_token_f1(
    texts: Sequence[str],
    gt_spans_list: Sequence[Sequence[tuple[int, int]]],
    pred_spans_list: Sequence[Sequence[tuple[int, int]]],
) -> dict[str, float]:
    """Word-token F1 (`\\w+` tokens overlapping manipulative character spans)."""
    tp = fp = fn = 0
    for text, gt_s, pr_s in zip(texts, gt_spans_list, pred_spans_list):
        gt_set = _span_char_set(gt_s)
        pr_set = _span_char_set(pr_s)
        for m in _WORD_RE.finditer(text):
            w_chars = range(m.start(), m.end())
            in_gt = any(c in gt_set for c in w_chars)
            in_pr = any(c in pr_set for c in w_chars)
            if in_gt and in_pr:
                tp += 1
            elif in_pr and not in_gt:
                fp += 1
            elif in_gt and not in_pr:
                fn += 1

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "word_token_f1": float(f1),
        "word_token_precision": float(prec),
        "word_token_recall": float(rec),
    }


def compute_semeval_span_f1(
    gt_spans_list: Sequence[Sequence[tuple[int, int]]],
    pred_spans_list: Sequence[Sequence[tuple[int, int]]],
) -> dict[str, float]:
    """Da San Martino et al. (2019/2020) fractional overlap span F1."""
    prec_num = 0.0
    prec_den = 0
    rec_num = 0.0
    rec_den = 0

    for gt_s, pr_s in zip(gt_spans_list, pred_spans_list):
        gt_m = merge_char_spans(gt_s)
        pr_m = merge_char_spans(pr_s)
        prec_den += len(pr_m)
        rec_den += len(gt_m)
        for pa, pb in pr_m:
            plen = max(pb - pa, 1)
            ov = sum(max(0, min(pb, gb) - max(pa, ga)) for ga, gb in gt_m)
            prec_num += min(1.0, ov / plen)
        for ga, gb in gt_m:
            glen = max(gb - ga, 1)
            ov = sum(max(0, min(pb, gb) - max(pa, ga)) for pa, pb in pr_m)
            rec_num += min(1.0, ov / glen)

    prec = prec_num / prec_den if prec_den > 0 else 0.0
    rec = rec_num / rec_den if rec_den > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "semeval_span_f1": float(f1),
        "semeval_span_precision": float(prec),
        "semeval_span_recall": float(rec),
    }


def compute_all_span_metrics(
    texts: Sequence[str],
    gt_spans_list: Sequence[Sequence[tuple[int, int]]],
    pred_spans_list: Sequence[Sequence[tuple[int, int]]],
) -> dict[str, float]:
    """Compute official char-index F1 + word-token F1 + SemEval fractional span F1."""
    out: dict[str, float] = {}
    out.update(compute_char_span_f1(gt_spans_list, pred_spans_list))
    out.update(compute_word_token_f1(texts, gt_spans_list, pred_spans_list))
    out.update(compute_semeval_span_f1(gt_spans_list, pred_spans_list))
    return out
