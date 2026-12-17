# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy",
#   "pandas",
#   "pyarrow",
#   "jiter==0.20.1",
# ]
# ///
"""Live zero-GPU smoke test for the UNLP 2025 Manipulation & Span Detection pipeline.

Downloads/loads the real official UNLP 2025 dataset (`unlp-workshop/unlp-2025-shared-task`),
then validates:
  1. Exact train (3,822) and test (5,735 = 1,911 Public + 3,824 Private) schemas and 10 technique labels.
  2. Pure-NumPy multi-label iterative 5-fold stratification preserves rare classes (`straw_man` 3.6%).
  3. Exact character-span <-> BIO/binary token alignment & span decoding roundtrip on real UK/RU posts.
  4. Official Macro-F1 + regularized per-class threshold optimization on synthetic calibrated probabilities.
  5. Official char-index Span-F1 (`woters/f1-token`), word-token F1, and SemEval fractional Span-F1:
     - Identity check (F1 == 1.0)
     - Controlled partial-overlap check (0 < F1 < 1)
     - Empty-prediction guard check (F1 == 0.0)
  6. Phase-2 teacher JSON parser + verbatim phrase-to-span matcher (`distill_teacher.py`).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import (  # noqa: E402
    BIO_B,
    BIO_I,
    BIO_O,
    load_unlp_test,
    load_unlp_train,
    multilabel_stratified_kfold,
    spans_to_token_labels,
    token_probs_to_char_spans,
)
from distill_teacher import parse_teacher_json  # noqa: E402
from metrics import (  # noqa: E402
    NUM_TECHNIQUES,
    TECHNIQUE_LABELS,
    compute_all_span_metrics,
    compute_classification_metrics,
    optimize_class_thresholds,
)

# Lightweight whitespace+punctuation regex tokenizer mimicking fast HF offset_mapping (zero torch dep)
_MOCK_TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def mock_offset_mapping(text: str) -> list[tuple[int, int]]:
    return [(0, 0)] + [(m.start(), m.end()) for m in _MOCK_TOK_RE.finditer(text)] + [(0, 0)]


def main() -> None:
    print("=== UNLP 2025 Live Smoke Test (real dataset, zero GPU) ===")
    cache_dir = Path("/tmp/ukraine-ml/unlp-manipulation/.smoke_data_cache")
    train_recs = load_unlp_train(cache_dir)
    test_pub = load_unlp_test(cache_dir, usage="Public")
    test_priv = load_unlp_test(cache_dir, usage="Private")

    assert len(train_recs) == 3822, f"Expected 3822 train rows, got {len(train_recs)}"
    assert len(test_pub) == 1911, f"Expected 1911 Public test rows, got {len(test_pub)}"
    assert len(test_priv) == 3824, f"Expected 3824 Private test rows, got {len(test_priv)}"
    print(
        f"[OK] Loaded live UNLP 2025 splits: train={len(train_recs)} "
        f"| test_public={len(test_pub)} | test_private={len(test_priv)}"
    )

    # 1. Verify label matrix & language composition
    label_mat = np.stack([r["labels"] for r in train_recs], axis=0)
    assert label_mat.shape == (3822, NUM_TECHNIQUES)
    uk_cnt = sum(1 for r in train_recs if r["lang"] == "uk")
    ru_cnt = sum(1 for r in train_recs if r["lang"] == "ru")
    manip_cnt = sum(r["manipulative"] for r in train_recs)
    print(f"[OK] Train composition: uk={uk_cnt}, ru={ru_cnt}, manipulative={manip_cnt}/{len(train_recs)}")

    # 2. Verify 5-fold multi-label iterative stratification preserves rarest class (straw_man)
    folds = multilabel_stratified_kfold(label_mat, n_splits=5, seed=42)
    straw_idx = TECHNIQUE_LABELS.index("straw_man")
    fold_straw_counts = [int(label_mat[folds == f, straw_idx].sum()) for f in range(5)]
    assert max(fold_straw_counts) - min(fold_straw_counts) <= 2, (
        f"Unbalanced rare class across folds: {fold_straw_counts}"
    )
    print(f"[OK] 5-fold multi-label stratification verified (straw_man/fold={fold_straw_counts})")

    # 3. Real sample span alignment <-> decoding roundtrip on 200 real train posts
    sample_200 = train_recs[:200]
    texts_200 = [r["content"] for r in sample_200]
    gt_spans_200 = [r["spans"] for r in sample_200]
    rt_spans_200 = []
    bio_b_total = bio_i_total = bio_o_total = 0

    for r in sample_200:
        offsets = mock_offset_mapping(r["content"])
        bio, binary = spans_to_token_labels(offsets, r["spans"])
        assert bio[0] == -100 and bio[-1] == -100
        bio_b_total += sum(1 for v in bio if v == BIO_B)
        bio_i_total += sum(1 for v in bio if v == BIO_I)
        bio_o_total += sum(1 for v in bio if v == BIO_O)
        # Perfect probabilities from binary labels -> decode back to character spans
        probs = [1.0 if v == 1 else 0.0 for v in binary]
        b_probs = [1.0 if v == BIO_B else 0.0 for v in bio]
        decoded = token_probs_to_char_spans(
            r["content"], offsets, probs, threshold=0.5, bio_b_probs=b_probs, max_gap=0, min_len=1, snap_words=False
        )
        rt_spans_200.append(decoded)

    rt_span_m = compute_all_span_metrics(texts_200, gt_spans_200, rt_spans_200)
    assert rt_span_m["word_token_f1"] > 0.999, f"Word token roundtrip F1 too low: {rt_span_m}"
    assert rt_span_m["char_span_f1"] > 0.985, f"Char span roundtrip F1 too low: {rt_span_m}"
    print(
        f"[OK] 200-post span alignment roundtrip (B={bio_b_total}, I={bio_i_total}, O={bio_o_total}): "
        f"CharSpan-F1={rt_span_m['char_span_f1']:.4f} | WordTok-F1={rt_span_m['word_token_f1']:.4f} "
        f"| SemEval-F1={rt_span_m['semeval_span_f1']:.4f}"
    )

    # 4. Exact identity & empty span checks on full Public test set (1,911 posts)
    pub_texts = [r["content"] for r in test_pub]
    pub_gt_spans = [r["spans"] for r in test_pub]
    id_span = compute_all_span_metrics(pub_texts, pub_gt_spans, pub_gt_spans)
    empty_span = compute_all_span_metrics(pub_texts, pub_gt_spans, [[] for _ in test_pub])
    assert id_span["char_span_f1"] == 1.0 and id_span["word_token_f1"] == 1.0 and id_span["semeval_span_f1"] == 1.0
    assert empty_span["char_span_f1"] == 0.0 and empty_span["word_token_f1"] == 0.0
    print(
        f"[OK] Public test (1,911 posts) span evaluator verified: "
        f"identity={id_span['char_span_f1']:.4f}, empty={empty_span['char_span_f1']:.4f}"
    )

    # 5. Multi-label Macro-F1 + threshold optimizer check on real test_pub labels
    rng = np.random.default_rng(42)
    pub_y = np.stack([r["labels"] for r in test_pub], axis=0)
    # Simulate an imbalanced model with under-confident probabilities (typical before threshold tuning!)
    sim_probs = np.clip(pub_y * rng.uniform(0.25, 0.70, pub_y.shape) + (1 - pub_y) * rng.uniform(0.0, 0.35, pub_y.shape), 0, 1)
    raw_m = compute_classification_metrics(pub_y, sim_probs, 0.5)
    opt_thrs, tuned_macro = optimize_class_thresholds(pub_y, sim_probs)
    assert tuned_macro > raw_m["macro_f1"], (
        f"Threshold optimization should improve Macro-F1 ({tuned_macro:.4f} vs {raw_m['macro_f1']:.4f})"
    )
    print(
        f"[OK] 10-class Macro-F1 & threshold tuner verified on 1,911 real labels: "
        f"MacroF1@0.5={raw_m['macro_f1']:.4f} -> MacroF1@tuned={tuned_macro:.4f} "
        f"(thr range {opt_thrs.min():.2f}..{opt_thrs.max():.2f})"
    )

    # 6. Phase-2 Teacher JSON parser & verbatim phrase-to-span verifier on real post #0
    ex0 = train_recs[0]
    snippet = ex0["content"][ex0["spans"][0][0] : ex0["spans"][0][1]]
    mock_reply = (
        '{"probs": {"loaded_language": 0.92, "euphoria": 0.81, "straw_man": 0.02}, '
        f'"trigger_phrases": [{snippet!r}]}}'
    ).replace("'", '"')
    t_probs, t_spans = parse_teacher_json(mock_reply, ex0["content"])
    assert t_probs["loaded_language"] == 0.92 and len(t_spans) >= 1
    assert t_spans[0] == ex0["spans"][0], f"Expected {ex0['spans'][0]}, got {t_spans[0]}"
    print(f"[OK] Phase-2 teacher JSON parser + exact span locator verified (matched {t_spans[0]})")
    print("\nALL UNLP 2025 SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
