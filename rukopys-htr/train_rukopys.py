"""Colab GPU training script for RUKOPYS Ukrainian Handwritten & Archival OCR.

Fine-tunes Qwen2.5-VL-7B-Instruct (or Qwen2.5-VL-3B-Instruct / Qwen3.5-4B) with
bf16 LoRA (recommended on A100 80GB / G4 96GB) or 4-bit QLoRA (L4 24GB / A100 40GB)
to jointly predict tight 0..1000 bounding boxes, region types, and exact transcriptions.

Key engineering features:
  - Exact RUKOPYS leaderboard image preprocessing (1568px long side, JPEG q92)
  - Assistant-only loss masking (no loss on prompt or vision tokens)
  - Optional Stage-1 silver self-training (`--include-silver --silver-max-samples 3000`)
    + oversampling of professional `annotator` GT over `volunteer` annotations
  - Official 48-page dev split (`dev_pages.txt`) strictly held out for validation
  - Gradient checkpointing, cosine LR schedule with warmup, bf16, Drive/local checkpointing
  - Automatic post-training official `kaggle_metric.py` v1.1 + WER evaluation on `dev`

Example Colab runs:
  # Fast high-ROI run on A100/G4 (GT train only, ~55 min on A100 / ~40 min on G4):
  python train_rukopys.py --model Qwen/Qwen2.5-VL-7B-Instruct --epochs 4 --image-size 1568

  # Budget QLoRA run on L4 24GB (~90 min):
  python train_rukopys.py --model Qwen/Qwen2.5-VL-3B-Instruct --qlora --image-size 1280 --epochs 4

  # Leaderboard-pushing run (silver + GT curriculum on G4 96GB / A100 80GB):
  python train_rukopys.py --model Qwen/Qwen2.5-VL-7B-Instruct --include-silver \
      --silver-max-samples 3000 --annotator-repeat 2 --epochs 3 --image-size 1568
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import (  # noqa: E402
    RUKOPYS_PROMPT,
    build_chat_messages,
    download_split,
    format_target_json,
    prepare_image,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_output_dir(run_name: str) -> Path:
    """Prefer Google Drive if mounted in Colab, otherwise `/content/out/<run_name>`."""
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.exists():
        return drive_root / "ukraine-ml" / "rukopys-htr" / run_name
    return Path("/content/out/rukopys-htr") / run_name


class RukopysSFTDataset(Dataset):
    """On-the-fly image-loading dataset returning `(prepared_pil_image, target_json)`."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        image_size: int = 1568,
        max_regions_per_page: int = 120,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.max_regions_per_page = max_regions_per_page

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        img, sent_size = prepare_image(rec["image_path"], long_side=self.image_size)
        regions = rec["regions"][: self.max_regions_per_page]
        target_json = format_target_json(
            regions,
            image_width=rec["image_width"],
            image_height=rec["image_height"],
            compact=True,
        )
        return {
            "page_id": rec["page_id"],
            "image": img,
            "sent_size": sent_size,
            "target_json": target_json,
        }


class QwenVLAssistantMaskCollator:
    """Collator for Qwen2.5-VL / Qwen3.5-VL that masks non-assistant tokens to -100."""

    def __init__(self, processor: Any, max_seq_len: int = 6144) -> None:
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_seq_len = max_seq_len

        # Locate exact assistant header tokens for Qwen ChatML: `<|im_start|>assistant\n`
        self.assistant_header_ids = self.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )
        self.pad_id = self.tokenizer.pad_token_id
        # Vision special tokens that should never contribute to LM loss
        self.ignore_token_ids = {
            tid
            for tok in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>")
            if (tid := self.tokenizer.convert_tokens_to_ids(tok)) is not None
            and tid != self.tokenizer.unk_token_id
        }

    def _find_assistant_start(self, input_ids: list[int]) -> int:
        hdr = self.assistant_header_ids
        if not hdr:
            return 0
        hlen = len(hdr)
        # Search from right in case prompt mentions similar text
        for i in range(len(input_ids) - hlen, -1, -1):
            if input_ids[i : i + hlen] == hdr:
                return i + hlen
        return 0

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        texts: list[str] = []
        images = []
        for item in batch:
            messages = build_chat_messages(
                image=item["image"],
                target_json=item["target_json"],
                prompt=RUKOPYS_PROMPT,
            )
            try:
                txt = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                txt = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            texts.append(txt)
            images.append(item["image"])

        model_inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )

        labels = model_inputs["input_ids"].clone()
        for row_idx in range(labels.size(0)):
            ids_list = labels[row_idx].tolist()
            start = self._find_assistant_start(ids_list)
            labels[row_idx, :start] = -100
            if self.pad_id is not None:
                labels[row_idx][labels[row_idx] == self.pad_id] = -100
            for tid in self.ignore_token_ids:
                labels[row_idx][labels[row_idx] == tid] = -100

        model_inputs["labels"] = labels
        return model_inputs


def build_training_records(
    data_dir: Optional[str],
    include_silver: bool,
    silver_max_samples: int,
    annotator_repeat: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Assemble training records (strictly excluding official 48-page dev split)."""
    train_gt = download_split("train_no_dev", data_dir=data_dir, with_images=True)
    dev_gt = download_split("dev", data_dir=data_dir, with_images=True)

    records: list[dict[str, Any]] = []
    for rec in train_gt:
        reps = annotator_repeat if rec.get("annotation_source") == "annotator" else 1
        records.extend([rec] * reps)

    if include_silver:
        silver = download_split("silver", data_dir=data_dir, with_images=True)
        rng = random.Random(seed)
        rng.shuffle(silver)
        if silver_max_samples > 0:
            silver = silver[:silver_max_samples]
        records.extend(silver)
        print(
            f"Combined training set: {len(train_gt)} GT pages (expanded to {len(records) - len(silver)} "
            f"with annotator_repeat={annotator_repeat}) + {len(silver)} silver pages = {len(records)} total"
        )
    else:
        print(
            f"GT-only training set: {len(train_gt)} pages (expanded to {len(records)} "
            f"with annotator_repeat={annotator_repeat}); held-out official dev: {len(dev_gt)} pages"
        )

    random.Random(seed).shuffle(records)
    return records, dev_gt


def train(args: argparse.Namespace) -> None:
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    set_seed(args.seed)
    out_dir = Path(args.out_dir) if args.out_dir else default_output_dir(args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )
    print(f"Output directory: {out_dir}")

    train_records, dev_records = build_training_records(
        data_dir=args.data_dir,
        include_silver=args.include_silver,
        silver_max_samples=args.silver_max_samples,
        annotator_repeat=args.annotator_repeat,
        seed=args.seed,
    )
    if args.max_train_samples:
        train_records = train_records[: args.max_train_samples]

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=args.min_pixels,
        max_pixels=args.image_size * args.image_size,
        trust_remote_code=True,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    quant_config = None
    if args.qlora:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config
    if args.attn_impl:
        model_kwargs["attn_implementation"] = args.attn_impl

    model = None
    if "qwen2.5-vl" in args.model.lower() or "qwen2_5_vl" in args.model.lower():
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                args.model, **model_kwargs
            )
        except Exception:
            model = None
    if model is None:
        model = AutoModelForImageTextToText.from_pretrained(args.model, **model_kwargs)

    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = [m.strip() for m in args.lora_targets.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = RukopysSFTDataset(train_records, image_size=args.image_size)
    dev_ds = RukopysSFTDataset(dev_records, image_size=args.image_size)
    collator = QwenVLAssistantMaskCollator(processor, max_seq_len=args.max_seq_len)

    optim_name = "paged_adamw_8bit" if args.qlora else "adamw_torch_fused"
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=1.0,
        bf16=True,
        fp16=False,
        optim=optim_name,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=collator,
    )

    trainer.train(resume_from_checkpoint=args.resume)

    best_dir = out_dir / "best_adapter"
    trainer.model.save_pretrained(str(best_dir))
    processor.save_pretrained(str(best_dir))
    print(f"Saved best LoRA adapter + processor to {best_dir}")

    if args.eval_after_train:
        del trainer, model
        torch.cuda.empty_cache()
        from eval_rukopys import run_gpu_evaluation

        run_gpu_evaluation(
            model_id=args.model,
            adapter_path=str(best_dir),
            split=args.eval_split,
            out_dir=out_dir / f"eval_{args.eval_split}",
            data_dir=args.data_dir,
            image_size=args.image_size,
            load_in_4bit=args.qlora,
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train Qwen2.5-VL LoRA/QLoRA on RUKOPYS HTR")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct",
                    help="Base VLM (e.g. Qwen/Qwen2.5-VL-7B-Instruct, Qwen/Qwen2.5-VL-3B-Instruct, Qwen/Qwen3.5-4B)")
    ap.add_argument("--run-name", default="qwen25vl-7b-lora")
    ap.add_argument("--out-dir", default=None, help="Output dir (defaults to Drive if mounted, else /content/out/...)")
    ap.add_argument("--data-dir", default=None, help="Optional local RUKOPYS dataset directory")
    ap.add_argument("--image-size", type=int, default=1568, help="Long-side resize (1568 matches leaderboard)")
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--epochs", type=float, default=4.0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16, help="Effective batch size = batch_size * grad_accum")
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--qlora", action="store_true", help="Enable 4-bit NF4 QLoRA (for L4 24GB / A100 40GB)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument(
        "--lora-targets",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated linear module names for LoRA (covers LLM + vision merger projections)",
    )
    ap.add_argument("--attn-impl", default="sdpa", help="sdpa or flash_attention_2")
    ap.add_argument("--include-silver", action="store_true", help="Include auto-annotated silver split")
    ap.add_argument("--silver-max-samples", type=int, default=3000, help="Cap silver pages (0 = all 8,930)")
    ap.add_argument("--annotator-repeat", type=int, default=2, help="Repeat factor for professional annotator GT")
    ap.add_argument("--max-train-samples", type=int, default=None, help="Debug cap on training samples")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--resume", default=None, help="Path to checkpoint directory to resume from")
    ap.add_argument("--eval-after-train", action="store_true", default=True)
    ap.add_argument("--no-eval-after-train", dest="eval_after_train", action="store_false")
    ap.add_argument("--eval-split", default="dev", choices=["dev", "test"])
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    train(parse_args())
