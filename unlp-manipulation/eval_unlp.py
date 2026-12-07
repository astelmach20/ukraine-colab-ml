"""Evaluation script for trained UNLP 2025 fold checkpoint(s) on official Public & Private test sets.

Loads 1..K fold checkpoints from `--checkpoint-dir`, averages technique probabilities and
per-token manipulation probabilities (fold ensemble), applies OOF-tuned thresholds, writes
official Kaggle submission CSVs (`submission_techniques.csv`, `submission_spans.csv`), and
evaluates against `solution.csv` on Public (1,911), Private (3,824), and Full Test (5,735).

Example:
  python eval_unlp.py --checkpoint-dir /content/out/unlp-manipulation/mdeberta-v3-joint \
      --data-dir /content/data/unlp2025 --usage all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import load_unlp_test, token_probs_to_char_spans  # noqa: E402
from metrics import (  # noqa: E402
    TECHNIQUE_LABELS,
    UNLP_LEADERBOARD_REF,
    compute_all_span_metrics,
    compute_classification_metrics,
)
from model import UNLPJointModel  # noqa: E402
from train_unlp import UNLPDataset, make_collate_fn, predict_loader  # noqa: E402


def evaluate_checkpoint_dir(
    checkpoint_dir: Path,
    data_dir: str,
    usage: str = "all",
    batch_size: int = 32,
    max_gap: int = 2,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_cfg = json.loads((checkpoint_dir / "train_config.json").read_text(encoding="utf-8"))
    oof_summary_path = checkpoint_dir / "oof_summary.json"
    oof_summary = (
        json.loads(oof_summary_path.read_text(encoding="utf-8"))
        if oof_summary_path.exists()
        else {}
    )

    fold_dirs = sorted(p for p in checkpoint_dir.glob("fold_*") if (p / "best_model.pt").exists())
    if not fold_dirs:
        raise FileNotFoundError(f"No fold_*/best_model.pt checkpoints found in {checkpoint_dir}")

    tok_dir = checkpoint_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir if tok_dir.exists() else train_cfg["model"]), use_fast=True)

    test_records = load_unlp_test(data_dir=data_dir, usage=usage)
    test_ds = UNLPDataset(test_records, tokenizer, max_length=int(train_cfg.get("max_length", 512)))
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        collate_fn=make_collate_fn(tokenizer.pad_token_id or 0),
        pin_memory=(device.type == "cuda"),
    )

    ens_tech_probs = None
    ens_tok_probs = None
    ens_b_probs = None
    ref_preds = None

    for fdir in fold_dirs:
        model = UNLPJointModel(
            model_name=train_cfg["model"],
            span_head_type=train_cfg.get("span_head", "bio"),
            loss_type=train_cfg.get("loss_type", "asl"),
            dropout=float(train_cfg.get("dropout", 0.15)),
        ).to(device)
        state = torch.load(fdir / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        preds = predict_loader(model, loader, device, use_bf16=use_bf16)

        if ens_tech_probs is None:
            ref_preds = preds
            ens_tech_probs = preds["tech_probs"].copy()
            ens_tok_probs = [p.copy() for p in preds["token_manip_probs"]]
            ens_b_probs = [p.copy() if p is not None else None for p in preds["token_b_probs"]]
        else:
            ens_tech_probs += preds["tech_probs"]
            for i in range(len(ens_tok_probs)):
                ens_tok_probs[i] += preds["token_manip_probs"][i]
                if ens_b_probs[i] is not None and preds["token_b_probs"][i] is not None:
                    ens_b_probs[i] += preds["token_b_probs"][i]
        print(f"  Scored {fdir.name} on {len(test_records)} test posts")

    assert ref_preds is not None and ens_tech_probs is not None and ens_tok_probs is not None and ens_b_probs is not None
    n_folds = len(fold_dirs)
    ens_tech_probs /= n_folds
    ens_tok_probs = [p / n_folds for p in ens_tok_probs]
    ens_b_probs = [p / n_folds if p is not None else None for p in ens_b_probs]

    # Thresholds from OOF summary (fallback 0.5)
    thrs_map = oof_summary.get("global_class_thresholds", {})
    thrs = np.array([float(thrs_map.get(lbl, 0.5)) for lbl in TECHNIQUE_LABELS], dtype=np.float64)
    span_thr = float(oof_summary.get("global_span_threshold", 0.5))

    pred_spans = [
        token_probs_to_char_spans(txt, off, mp, threshold=span_thr, bio_b_probs=bp, max_gap=max_gap)
        for txt, off, mp, bp in zip(ref_preds["texts"], ref_preds["offsets"], ens_tok_probs, ens_b_probs)
    ]

    # Evaluate overall and separately on Public / Private slices
    eval_out: dict[str, Any] = {
        "checkpoint_dir": str(checkpoint_dir),
        "model": train_cfg["model"],
        "n_folds_ensembled": n_folds,
        "span_threshold": span_thr,
        "class_thresholds": dict(zip(TECHNIQUE_LABELS, thrs.tolist())),
        "splits": {},
    }

    usages = [r["usage"] for r in test_records]
    slice_specs = [("all", list(range(len(test_records))))]
    for u in ("Public", "Private"):
        idxs = [i for i, tag in enumerate(usages) if tag == u]
        if idxs:
            slice_specs.append((u.lower(), idxs))

    for sname, idxs in slice_specs:
        gt_y = ref_preds["gt_labels"][idxs]
        pr_y = ens_tech_probs[idxs]
        cls_m = compute_classification_metrics(gt_y, pr_y, thrs)
        sp_m = compute_all_span_metrics(
            [ref_preds["texts"][i] for i in idxs],
            [ref_preds["gt_spans"][i] for i in idxs],
            [pred_spans[i] for i in idxs],
        )
        eval_out["splits"][sname] = {
            "n_posts": len(idxs),
            "macro_f1": cls_m["macro_f1"],
            "micro_f1": cls_m["micro_f1"],
            "per_class": cls_m["per_class"],
            "span_metrics": sp_m,
        }

    # Save Kaggle-format submission CSVs
    bin_preds = (ens_tech_probs >= thrs[None, :]).astype(int)
    sub_tc = pd.DataFrame(bin_preds, columns=TECHNIQUE_LABELS)
    sub_tc.insert(0, "id", ref_preds["ids"])
    sub_tc.to_csv(checkpoint_dir / f"submission_techniques_{usage}.csv", index=False)

    sub_sd = pd.DataFrame(
        {
            "id": ref_preds["ids"],
            "trigger_words": [str(sp) if sp else "" for sp in pred_spans],
        }
    )
    sub_sd.to_csv(checkpoint_dir / f"submission_spans_{usage}.csv", index=False)
    (checkpoint_dir / f"test_eval_{usage}.json").write_text(
        json.dumps(eval_out, indent=2), encoding="utf-8"
    )

    print(f"\n==================== UNLP 2025 TEST EVAL ({n_folds}-fold ensemble) ====================")
    for sname, sm in eval_out["splits"].items():
        sp = sm["span_metrics"]
        print(
            f"  [{sname:7s} n={sm['n_posts']:4d}] Macro-F1={sm['macro_f1']:.5f} "
            f"| CharSpan-F1={sp['char_span_f1']:.5f} | WordTok-F1={sp['word_token_f1']:.5f} "
            f"| SemEval-F1={sp['semeval_span_f1']:.5f}"
        )
    print("  Private Leaderboard Targets:")
    print(f"    Subtask 1 Macro-F1 : #1 GA={UNLP_LEADERBOARD_REF['subtask1_macro_f1'][0][1]:.5f} | #3 CVisBetter={UNLP_LEADERBOARD_REF['subtask1_macro_f1'][2][1]:.5f}")
    print(f"    Subtask 2 Span-F1  : #1 GA={UNLP_LEADERBOARD_REF['subtask2_span_f1'][0][1]:.5f} | #2 CVisBetter={UNLP_LEADERBOARD_REF['subtask2_span_f1'][1][1]:.5f}")
    print("===================================================================================\n")
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate UNLP 2025 model ensemble on official test set")
    ap.add_argument("--checkpoint-dir", required=True, help="Directory with fold_*/best_model.pt")
    ap.add_argument("--data-dir", default="/content/data/unlp2025")
    ap.add_argument("--usage", default="all", choices=["all", "Public", "Private"])
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-gap", type=int, default=2)
    args = ap.parse_args()
    evaluate_checkpoint_dir(
        checkpoint_dir=Path(args.checkpoint_dir),
        data_dir=args.data_dir,
        usage=args.usage,
        batch_size=args.batch_size,
        max_gap=args.max_gap,
    )


if __name__ == "__main__":
    main()
