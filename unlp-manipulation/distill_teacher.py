"""Phase-2 Teacher Distillation Generator for UNLP 2025 Manipulation & Span Detection.

Uses a strong 12B Ukrainian-capable instruction LLM on Colab A100/G4:
  - `lapa-llm/lapa-v0.1.3-instruct` (Ukrainian-specialized Gemma-3 12B derivative)
  - OR `google/gemma-3-12b-it`

Produces soft 10-class probabilities (`0.0..1.0` per technique) + verified trigger span
character offsets saved as `teacher_soft_train.parquet`, which plugs directly into:
  python train_unlp.py --model FacebookAI/xlm-roberta-large \
      --teacher-preds /content/out/unlp-teacher/teacher_soft_train.parquet --distill-alpha 0.3

Note on UNLP 2025 rules: Do NOT ingest extra external Telegram corpora if submitting to
the official Kaggle track; distilling on the official train set (or non-Telegram news
corpora with research-permissive licenses) fully complies with task rules.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import load_unlp_train  # noqa: E402
from metrics import TECHNIQUE_LABELS, merge_char_spans  # noqa: E402

TEACHER_SYSTEM_PROMPT = (
    "You are an expert Ukrainian & Russian media-literacy analyst from Texty.org.ua. "
    "Analyze the social-media post for the 10 UNLP 2025 manipulation techniques:\n"
    + ", ".join(TECHNIQUE_LABELS)
    + "\nReturn ONLY valid JSON with two keys:\n"
    '1. "probs": object mapping EVERY one of the 10 technique names to a calibrated probability in [0.0, 1.0].\n'
    '2. "trigger_phrases": array of exact verbatim substrings copied from the post that carry manipulative rhetoric (empty list [] if none).'
)


def match_phrases_to_spans(text: str, phrases: list[str]) -> list[tuple[int, int]]:
    """Locate verbatim teacher-extracted trigger phrases inside `text` as `(start, end)` spans."""
    spans: list[tuple[int, int]] = []
    for phrase in phrases:
        p = str(phrase).strip()
        if len(p) < 3:
            continue
        start = 0
        while True:
            idx = text.find(p, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(p)))
            start = idx + len(p)
    return merge_char_spans(spans, max_gap=0)


def parse_teacher_json(raw: str, text: str) -> tuple[dict[str, float], list[tuple[int, int]]]:
    """Robustly parse teacher JSON reply into 10 probabilities + char spans."""
    m = re.search(r"\{.*\}", raw, flags=re.S)
    probs = {k: 0.0 for k in TECHNIQUE_LABELS}
    spans: list[tuple[int, int]] = []
    if not m:
        return probs, spans
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return probs, spans

    raw_probs = obj.get("probs") or {}
    for k in TECHNIQUE_LABELS:
        try:
            probs[k] = float(max(0.0, min(1.0, float(raw_probs.get(k, 0.0)))))
        except (TypeError, ValueError):
            probs[k] = 0.0

    phrases = obj.get("trigger_phrases") or []
    if isinstance(phrases, list):
        spans = match_phrases_to_spans(text, phrases)
    return probs, spans


def run_teacher_generation(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_ckpt = out_path.with_suffix(".jsonl")

    records = load_unlp_train(args.data_dir)
    if args.limit:
        records = records[: args.limit]

    done_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    if jsonl_ckpt.exists():
        for line in jsonl_ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_ids.add(r["id"])
                rows.append(r)
        print(f"Resumed {len(done_ids)} teacher-labeled posts from {jsonl_ckpt}")

    quant_cfg = None
    if args.load_in_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=quant_cfg,
        trust_remote_code=True,
    )
    model.eval()

    with open(jsonl_ckpt, "a", encoding="utf-8") as fh:
        for idx, rec in enumerate(records, 1):
            if rec["id"] in done_ids:
                continue
            messages = [
                {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Post:\n{rec['content']}"},
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(
                model.device
            )
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            reply = tokenizer.decode(
                gen_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            probs, spans = parse_teacher_json(reply, rec["content"])
            row = {
                "id": rec["id"],
                **probs,
                "trigger_words": str(spans) if spans else "",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            rows.append(row)
            if idx % 25 == 0 or idx == len(records):
                print(f"[{idx:4d}/{len(records)}] teacher-labeled id={rec['id'][:10]}... spans={len(spans)}")

    pd.DataFrame(rows).to_parquet(out_path, index=False)
    print(f"Saved {len(rows)} teacher soft-label rows to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase-2 Teacher Soft-Label Generator for UNLP 2025")
    ap.add_argument(
        "--teacher-model",
        default="lapa-llm/lapa-v0.1.3-instruct",
        help="Teacher LLM (lapa-llm/lapa-v0.1.3-instruct or google/gemma-3-12b-it)",
    )
    ap.add_argument("--data-dir", default="/content/data/unlp2025")
    ap.add_argument("--out-file", default="/content/out/unlp-teacher/teacher_soft_train.parquet")
    ap.add_argument("--load-in-4bit", action="store_true", help="Use 4-bit NF4 on L4/A100-40GB")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="Optional debug cap on posts")
    args = ap.parse_args()
    run_teacher_generation(args)


if __name__ == "__main__":
    main()
