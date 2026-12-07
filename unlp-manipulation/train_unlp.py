"""Colab GPU training script for UNLP 2025 Ukrainian/Russian Telegram Manipulation & Span Detector.

Joint multi-task Transformer (`microsoft/mdeberta-v3-base` or `FacebookAI/xlm-roberta-large`):
  - Head A: 10-class multi-label manipulation technique classifier (ASL or Class-Balanced Focal BCE)
  - Head B: BIO / binary character-span tagger with exact offset-mapping alignment
  - Aux Head: Binary `manipulative` post classifier
  - Automatic per-class threshold optimization & span threshold tuning on OOF/dev
  - Optional Phase-2 Teacher Distillation (`--teacher-preds teacher_soft.parquet --distill-alpha 0.3`)

Example Colab runs:
  # Fast 20-min baseline on L4/A100 (mDeBERTa-v3-base, 5-fold CV):
  python train_unlp.py --model microsoft/mdeberta-v3-base --folds 5 --epochs 5

  # Strong leaderboard run on A100/G4 (XLM-RoBERTa-large, 5-fold CV, ~45 min):
  python train_unlp.py --model FacebookAI/xlm-roberta-large --folds 5 --epochs 5 \
      --batch-size 8 --grad-accum 2 --lr 1.5e-5 --grad-ckpt

  # Phase-2 Teacher-Student Distillation (after running distill_teacher.py with Lapa-12B or Gemma-3-12B):
  python train_unlp.py --model FacebookAI/xlm-roberta-large --folds 5 --epochs 5 \
      --teacher-preds /content/out/unlp-teacher/teacher_soft_train.parquet --distill-alpha 0.3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import (  # noqa: E402
    load_unlp_train,
    multilabel_stratified_kfold,
    spans_to_token_labels,
    token_probs_to_char_spans,
)
from metrics import (  # noqa: E402
    NUM_TECHNIQUES,
    TECHNIQUE_LABELS,
    UNLP_LEADERBOARD_REF,
    compute_all_span_metrics,
    compute_char_span_f1,
    compute_classification_metrics,
    optimize_class_thresholds,
    parse_spans,
)
from model import UNLPJointModel  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_output_dir(run_name: str) -> Path:
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "ukraine-ml" / "unlp-manipulation" / run_name
    return Path("/content/out/unlp-manipulation") / run_name


class UNLPDataset(Dataset):
    """Tokenized dataset returning input_ids, offset_mapping, technique labels, BIO/bin spans."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 512,
        teacher_map: Optional[dict[str, dict[str, Any]]] = None,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.teacher_map = teacher_map or {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        enc = self.tokenizer(
            rec["content"],
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        offsets = enc["offset_mapping"]
        bio_labels, bin_labels = spans_to_token_labels(offsets, rec["spans"])

        item: dict[str, Any] = {
            "id": rec["id"],
            "content": rec["content"],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "offset_mapping": offsets,
            "tech_labels": rec["labels"],
            "manip_label": float(rec["manipulative"]),
            "span_bio_labels": bio_labels,
            "span_bin_labels": bin_labels,
            "gt_spans": rec["spans"],
        }

        tinfo = self.teacher_map.get(rec["id"])
        if tinfo is not None:
            item["teacher_tech_probs"] = tinfo["tech_probs"]
            if tinfo.get("spans") is not None:
                _, t_bin = spans_to_token_labels(offsets, tinfo["spans"])
                item["teacher_span_probs"] = [
                    0.9 if v == 1 else (0.1 if v == 0 else 0.0) for v in t_bin
                ]
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)

        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        span_bio = torch.full((bsz, max_len), -100, dtype=torch.long)
        span_bin = torch.full((bsz, max_len), -100, dtype=torch.long)

        has_t_tech = all("teacher_tech_probs" in x for x in batch)
        has_t_span = all("teacher_span_probs" in x for x in batch)
        t_tech = torch.zeros((bsz, NUM_TECHNIQUES), dtype=torch.float32) if has_t_tech else None
        t_span = torch.zeros((bsz, max_len), dtype=torch.float32) if has_t_span else None

        for i, x in enumerate(batch):
            L = len(x["input_ids"])
            input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = torch.tensor(x["attention_mask"], dtype=torch.long)
            span_bio[i, :L] = torch.tensor(x["span_bio_labels"], dtype=torch.long)
            span_bin[i, :L] = torch.tensor(x["span_bin_labels"], dtype=torch.long)
            if has_t_tech and t_tech is not None:
                t_tech[i] = torch.tensor(x["teacher_tech_probs"], dtype=torch.float32)
            if has_t_span and t_span is not None:
                t_span[i, :L] = torch.tensor(x["teacher_span_probs"], dtype=torch.float32)

        out: dict[str, Any] = {
            "ids": [x["id"] for x in batch],
            "contents": [x["content"] for x in batch],
            "offset_mappings": [x["offset_mapping"] for x in batch],
            "gt_spans": [x["gt_spans"] for x in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "tech_labels": torch.tensor(np.stack([x["tech_labels"] for x in batch]), dtype=torch.float32),
            "manip_labels": torch.tensor([x["manip_label"] for x in batch], dtype=torch.float32),
            "span_bio_labels": span_bio,
            "span_bin_labels": span_bin,
        }
        if t_tech is not None:
            out["teacher_tech_probs"] = t_tech
        if t_span is not None:
            out["teacher_span_probs"] = t_span
        return out

    return collate


def compute_capped_pos_weights(records: list[dict[str, Any]], cap: float = 6.0) -> torch.Tensor:
    """Compute smoothed, capped inverse-frequency pos_weight for the 10 technique classes."""
    mat = np.stack([r["labels"] for r in records], axis=0)
    pos = mat.sum(axis=0).clip(min=1.0)
    neg = len(records) - pos
    # sqrt-dampened ratio capped at `cap` prevents gradient explosion on 3.6% rare classes
    weights = np.minimum(cap, np.sqrt(neg / pos))
    return torch.tensor(weights, dtype=torch.float32)


def load_teacher_predictions(path: Optional[str]) -> dict[str, dict[str, Any]]:
    """Load optional Phase-2 teacher soft labels generated by `distill_teacher.py`."""
    if not path:
        return {}
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    teacher_map: dict[str, dict[str, Any]] = {}
    for row in df.to_dict("records"):
        probs = np.array([float(row[c]) for c in TECHNIQUE_LABELS], dtype=np.float32)
        spans = parse_spans(row.get("trigger_words")) if "trigger_words" in row else None
        teacher_map[str(row["id"])] = {"tech_probs": probs, "spans": spans}
    print(f"Loaded Phase-2 teacher soft labels for {len(teacher_map)} posts from {path}")
    return teacher_map


@torch.no_grad()
def predict_loader(
    model: UNLPJointModel,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run inference on a DataLoader and collect probabilities + token offset mappings."""
    model.eval()
    all_ids: list[str] = []
    all_texts: list[str] = []
    all_tech_probs: list[np.ndarray] = []
    all_manip_probs: list[np.ndarray] = []
    all_gt_labels: list[np.ndarray] = []
    all_gt_spans: list[list[tuple[int, int]]] = []
    all_offsets: list[list[tuple[int, int]]] = []
    all_token_manip_probs: list[np.ndarray] = []
    all_token_b_probs: list[Optional[np.ndarray]] = []

    amp_dtype = torch.bfloat16 if (use_bf16 and torch.cuda.is_bf16_supported()) else torch.float16
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask)

        tech_p = torch.sigmoid(out["tech_logits"]).float().cpu().numpy()
        manip_p = torch.sigmoid(out["manip_logits"]).float().cpu().numpy()
        span_p, b_p = model.extract_span_probs(out["span_logits"].float())
        span_p_np = span_p.cpu().numpy()
        b_p_np = b_p.cpu().numpy() if b_p is not None else None

        all_ids.extend(batch["ids"])
        all_texts.extend(batch["contents"])
        all_tech_probs.append(tech_p)
        all_manip_probs.append(manip_p)
        all_gt_labels.append(batch["tech_labels"].numpy())
        all_gt_spans.extend(batch["gt_spans"])
        for i, off in enumerate(batch["offset_mappings"]):
            L = len(off)
            all_offsets.append(off)
            all_token_manip_probs.append(span_p_np[i, :L])
            all_token_b_probs.append(b_p_np[i, :L] if b_p_np is not None else None)

    return {
        "ids": all_ids,
        "texts": all_texts,
        "tech_probs": np.concatenate(all_tech_probs, axis=0),
        "manip_probs": np.concatenate(all_manip_probs, axis=0),
        "gt_labels": np.concatenate(all_gt_labels, axis=0),
        "gt_spans": all_gt_spans,
        "offsets": all_offsets,
        "token_manip_probs": all_token_manip_probs,
        "token_b_probs": all_token_b_probs,
    }


def tune_span_threshold(
    preds: dict[str, Any],
    min_thr: float = 0.25,
    max_thr: float = 0.75,
    step: float = 0.05,
    max_gap: int = 2,
) -> tuple[float, float, list[list[tuple[int, int]]]]:
    """Grid-search token manipulation threshold maximizing official char_span_f1."""
    best_thr = 0.5
    best_f1 = -1.0
    best_spans: list[list[tuple[int, int]]] = []

    for thr in np.arange(min_thr, max_thr + 1e-9, step):
        decoded = [
            token_probs_to_char_spans(
                txt, off, mp, threshold=float(thr), bio_b_probs=bp, max_gap=max_gap
            )
            for txt, off, mp, bp in zip(
                preds["texts"], preds["offsets"], preds["token_manip_probs"], preds["token_b_probs"]
            )
        ]
        f1 = compute_char_span_f1(preds["gt_spans"], decoded)["char_span_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
            best_spans = decoded
    return best_thr, float(best_f1), best_spans


def train_one_fold(
    fold: int,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    tokenizer: Any,
    teacher_map: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n==================== FOLD {fold} (train={len(train_records)}, val={len(val_records)}) ====================")
    train_ds = UNLPDataset(train_records, tokenizer, max_length=args.max_length, teacher_map=teacher_map)
    val_ds = UNLPDataset(val_records, tokenizer, max_length=args.max_length)
    collate = make_collate_fn(tokenizer.pad_token_id or 0)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=(device.type == "cuda"),
    )

    pos_weight = compute_capped_pos_weights(train_records, cap=args.pos_weight_cap)
    model = UNLPJointModel(
        model_name=args.model,
        span_head_type=args.span_head,
        loss_type=args.loss_type,
        pos_weight=pos_weight,
        span_loss_weight=args.span_loss_weight,
        aux_manip_weight=args.aux_manip_weight,
        dropout=args.dropout,
        span_pos_weight=args.span_pos_weight,
        distill_alpha=args.distill_alpha if teacher_map else 0.0,
        distill_temp=args.distill_temp,
        gradient_checkpointing=args.grad_ckpt,
    ).to(device)

    # Differential learning rates: smaller LR on pretrained backbone, 5x higher on task heads
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    backbone_decay, backbone_nodecay, head_decay, head_nodecay = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = name.startswith("encoder.")
        is_nd = any(nd in name for nd in no_decay)
        if is_backbone and not is_nd:
            backbone_decay.append(param)
        elif is_backbone and is_nd:
            backbone_nodecay.append(param)
        elif not is_nd:
            head_decay.append(param)
        else:
            head_nodecay.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_decay, "lr": args.lr, "weight_decay": args.weight_decay},
            {"params": backbone_nodecay, "lr": args.lr, "weight_decay": 0.0},
            {"params": head_decay, "lr": args.lr * args.head_lr_mult, "weight_decay": args.weight_decay},
            {"params": head_nodecay, "lr": args.lr * args.head_lr_mult, "weight_decay": 0.0},
        ]
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    fold_dir = out_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    best_joint = -1.0
    best_preds: Optional[dict[str, Any]] = None
    best_meta: dict[str, Any] = {}

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader, 1):
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "tech_labels": batch["tech_labels"].to(device),
                "manip_labels": batch["manip_labels"].to(device),
                "span_bio_labels": batch["span_bio_labels"].to(device),
                "span_bin_labels": batch["span_bin_labels"].to(device),
            }
            if "teacher_tech_probs" in batch:
                kwargs["teacher_tech_probs"] = batch["teacher_tech_probs"].to(device)
            if "teacher_span_probs" in batch:
                kwargs["teacher_span_probs"] = batch["teacher_span_probs"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                out = model(**kwargs)
                loss = out["loss"] / args.grad_accum

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(out["loss"].item())
            n_batches += 1

            if step % args.grad_accum == 0 or step == len(train_loader):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # Validation with threshold tuning
        val_preds = predict_loader(model, val_loader, device, use_bf16=use_bf16)
        raw_cls = compute_classification_metrics(val_preds["gt_labels"], val_preds["tech_probs"], 0.5)
        opt_thrs, tuned_macro = optimize_class_thresholds(val_preds["gt_labels"], val_preds["tech_probs"])
        span_thr, span_f1, _ = tune_span_threshold(val_preds)
        joint_score = 0.5 * tuned_macro + 0.5 * span_f1
        elapsed = time.perf_counter() - t0

        print(
            f"  [Fold {fold} Ep {epoch}/{args.epochs}] loss={running_loss / max(n_batches, 1):.4f} "
            f"| MacroF1@0.5={raw_cls['macro_f1']:.4f} MacroF1@tuned={tuned_macro:.4f} "
            f"| SpanF1@{span_thr:.2f}={span_f1:.4f} | Joint={joint_score:.4f} ({elapsed:.1f}s)"
        )

        if joint_score > best_joint:
            best_joint = joint_score
            best_preds = val_preds
            best_meta = {
                "fold": fold,
                "best_epoch": epoch,
                "model_name": args.model,
                "span_head": args.span_head,
                "max_length": args.max_length,
                "val_macro_f1_default": raw_cls["macro_f1"],
                "val_macro_f1_tuned": tuned_macro,
                "val_span_f1": span_f1,
                "val_joint": joint_score,
                "class_thresholds": opt_thrs.tolist(),
                "span_threshold": span_thr,
            }
            torch.save(model.state_dict(), fold_dir / "best_model.pt")
            (fold_dir / "fold_meta.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")

    assert best_preds is not None
    return {"meta": best_meta, "oof_preds": best_preds}


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Joint Multi-Task UNLP 2025 Manipulation & Span Detector")
    ap.add_argument("--model", default="microsoft/mdeberta-v3-base",
                    help="Encoder backbone (microsoft/mdeberta-v3-base or FacebookAI/xlm-roberta-large)")
    ap.add_argument("--run-name", default="mdeberta-v3-joint")
    ap.add_argument("--data-dir", default="/content/data/unlp2025")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--folds", type=int, default=5, help="Total CV folds (default 5)")
    ap.add_argument("--run-folds", default="all", help="Comma-separated fold indices to run (e.g. '0' or 'all')")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--head-lr-mult", type=float, default=5.0)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--loss-type", default="asl", choices=["asl", "focal_bce"])
    ap.add_argument("--pos-weight-cap", type=float, default=5.0)
    ap.add_argument("--span-head", default="bio", choices=["bio", "binary"])
    ap.add_argument("--span-loss-weight", type=float, default=1.0)
    ap.add_argument("--span-pos-weight", type=float, default=2.0)
    ap.add_argument("--aux-manip-weight", type=float, default=0.25)
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing (recommended for xlm-r-large)")
    # Phase-2 Teacher Distillation hook
    ap.add_argument("--teacher-preds", default=None, help="Optional parquet/csv of soft teacher labels from distill_teacher.py")
    ap.add_argument("--distill-alpha", type=float, default=0.30, help="Weight on teacher distillation loss (0..1)")
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) if args.out_dir else default_output_dir(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    records = load_unlp_train(args.data_dir)
    teacher_map = load_teacher_predictions(args.teacher_preds)
    label_mat = np.stack([r["labels"] for r in records], axis=0)
    fold_ids = multilabel_stratified_kfold(label_mat, n_splits=args.folds, seed=args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.save_pretrained(str(out_dir / "tokenizer"))

    selected_folds = (
        list(range(args.folds))
        if args.run_folds == "all"
        else [int(x.strip()) for x in args.run_folds.split(",") if x.strip()]
    )

    oof_ids, oof_texts, oof_gt_labels, oof_tech_probs = [], [], [], []
    oof_gt_spans, oof_offsets, oof_tok_probs, oof_b_probs = [], [], [], []
    fold_summaries = []

    for fold in selected_folds:
        tr_recs = [records[i] for i in range(len(records)) if fold_ids[i] != fold]
        va_recs = [records[i] for i in range(len(records)) if fold_ids[i] == fold]
        res = train_one_fold(fold, tr_recs, va_recs, tokenizer, teacher_map, args, out_dir, device)
        fold_summaries.append(res["meta"])
        p = res["oof_preds"]
        oof_ids.extend(p["ids"])
        oof_texts.extend(p["texts"])
        oof_gt_labels.append(p["gt_labels"])
        oof_tech_probs.append(p["tech_probs"])
        oof_gt_spans.extend(p["gt_spans"])
        oof_offsets.extend(p["offsets"])
        oof_tok_probs.extend(p["token_manip_probs"])
        oof_b_probs.extend(p["token_b_probs"])

    # Aggregate OOF predictions & compute global optimal thresholds
    oof_gt = np.concatenate(oof_gt_labels, axis=0)
    oof_prob = np.concatenate(oof_tech_probs, axis=0)
    global_thrs, oof_macro_f1 = optimize_class_thresholds(oof_gt, oof_prob)
    oof_cls_report = compute_classification_metrics(oof_gt, oof_prob, global_thrs)

    oof_bundle = {
        "texts": oof_texts,
        "gt_spans": oof_gt_spans,
        "offsets": oof_offsets,
        "token_manip_probs": oof_tok_probs,
        "token_b_probs": oof_b_probs,
    }
    global_span_thr, _, oof_pred_spans = tune_span_threshold(oof_bundle)
    oof_span_report = compute_all_span_metrics(oof_texts, oof_gt_spans, oof_pred_spans)

    summary = {
        "model": args.model,
        "folds_run": selected_folds,
        "oof_samples": len(oof_ids),
        "oof_macro_f1": oof_macro_f1,
        "oof_micro_f1": oof_cls_report["micro_f1"],
        "oof_span_metrics": oof_span_report,
        "global_class_thresholds": dict(zip(TECHNIQUE_LABELS, global_thrs.tolist())),
        "global_span_threshold": global_span_thr,
        "fold_summaries": fold_summaries,
    }
    (out_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n==================== UNLP 2025 OOF SUMMARY ====================")
    print(f"  Model                  : {args.model} (folds={selected_folds}, n={len(oof_ids)})")
    print(f"  Subtask 1 Macro-F1     : {oof_macro_f1:.4f} (Micro-F1={oof_cls_report['micro_f1']:.4f})")
    print(f"  Subtask 2 Char Span-F1 : {oof_span_report['char_span_f1']:.4f} (thr={global_span_thr:.2f})")
    print(f"  Subtask 2 Word Tok-F1  : {oof_span_report['word_token_f1']:.4f}")
    print(f"  Subtask 2 SemEval-F1   : {oof_span_report['semeval_span_f1']:.4f}")
    print("  Per-technique OOF F1:")
    for lbl in TECHNIQUE_LABELS:
        c = oof_cls_report["per_class"][lbl]
        print(f"    {lbl:25s}: F1={c['f1']:.4f} (P={c['precision']:.3f} R={c['recall']:.3f} thr={c['threshold']:.2f} sup={c['support']})")
    print("  UNLP 2025 Private Leaderboard Reference:")
    print(f"    Subtask 1: #1 GA={UNLP_LEADERBOARD_REF['subtask1_macro_f1'][0][1]:.5f} | #3 CVisBetter_SEU={UNLP_LEADERBOARD_REF['subtask1_macro_f1'][2][1]:.5f}")
    print(f"    Subtask 2: #1 GA={UNLP_LEADERBOARD_REF['subtask2_span_f1'][0][1]:.5f} | #2 CVisBetter_SEU={UNLP_LEADERBOARD_REF['subtask2_span_f1'][1][1]:.5f}")
    print("===============================================================\n")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
