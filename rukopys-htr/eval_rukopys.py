"""Official RUKOPYS evaluation script (composite metric v1.1 + WER + Pareto cost).

Computes:
  1. Official RUKOPYS Composite Score (kaggle_metric.py v1.1):
       0.15 * DetF1(IoU>=0.5) + 0.05 * ClassAcc + 0.30 * (1 - RegionCER) + 0.50 * (1 - PageCER)
  2. Normalized Region WER and Page WER (word-level Levenshtein on normalized text).
  3. Per-source breakdown: archive, dictation, school, university.
  4. Cost-per-1,000-pages Pareto estimate (from measured throughput + GPU hourly cost).

Can be run in two modes:
  A) End-to-end GPU inference + scoring on a base model or LoRA checkpoint:
       python eval_rukopys.py --model Qwen/Qwen2.5-VL-7B-Instruct \
           --adapter /content/out/rukopys-htr/best --split test --out-dir /content/out/eval_test
  B) Offline re-scoring of already saved predictions JSONL/directory (zero GPU needed):
       python eval_rukopys.py --predictions /path/to/preds.jsonl --split test
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kaggle_metric  # noqa: E402
from data_utils import (  # noqa: E402
    RUKOPYS_PROMPT,
    build_chat_messages,
    download_split,
    prepare_image,
)
from rukopys_normalize import extract_json, normalize  # noqa: E402

try:
    from rapidfuzz.distance import Levenshtein as _RFLev

    kaggle_metric._levenshtein = _RFLev.distance
except ImportError:
    pass


# Verified RUKOPYS Leaderboard reference frontier (v3.0 test, 382 pages, metric v1.1)
LEADERBOARD_BENCHMARKS = [
    ("Gemini 4 Neon (medium)", "api", 0.9672, 0.0247, 0.0373, 100.72),
    ("Gemini 4 Neon (low)", "api", 0.9671, 0.0264, 0.0372, 57.18),
    ("Gemini 4 Argon (medium)", "api", 0.9503, 0.0385, 0.0533, 19.16),
    ("ebinan92/Rukopys-OCR-4B (FT Qwen3.5-4B)", "open_weights", 0.8984, 0.0756, 0.1025, None),
    ("DocLayout-YOLOv10 + eldrar TrOCR", "pipeline", 0.8721, 0.0884, 0.1741, None),
    ("Qwen/Qwen3.8-Flash-Next (125B-A6B)", "open_weights", 0.8433, 0.1657, 0.1568, None),
    ("google/gemma-4-31B-it", "open_weights", 0.8225, 0.1892, 0.1336, None),
    ("Qwen/Qwen3.5-9B (zero-shot)", "open_weights", 0.6885, 0.3306, 0.2481, None),
    ("Qwen/Qwen3.5-4B (zero-shot)", "open_weights", 0.5929, 0.3529, 0.4311, None),
]

NAMED_KEYS = ("x_min", "y_min", "x_max", "y_max")


def _word_levenshtein(pred_words: list[str], gt_words: list[str]) -> int:
    """Exact Levenshtein distance over word token lists."""
    m, n = len(pred_words), len(gt_words)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        pw = pred_words[i - 1]
        for j in range(1, n + 1):
            cost = 0 if pw == gt_words[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def parse_model_reply_to_px(
    raw_reply: str,
    image_width: int,
    image_height: int,
    sent_size: Optional[tuple[int, int]] = None,
    declared_coords: str = "xy1000",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse raw model JSON reply into absolute-pixel RUKOPYS regions.

    Supports 0..1000 normalized boxes (default), 0..1 fractions, named x_min..y_max,
    and pixel coordinates of the sent image.
    """
    regs, _ = extract_json(raw_reply or "")
    if any(isinstance(r, dict) and all(k in r for k in NAMED_KEYS) for r in regs):
        converted = []
        for r in regs:
            if isinstance(r, dict) and all(k in r for k in NAMED_KEYS):
                r = {
                    **{k: v for k, v in r.items() if k not in NAMED_KEYS},
                    "bbox": [r[k] for k in NAMED_KEYS],
                }
            converted.append(r)
        raw_for_norm = json.dumps(converted, ensure_ascii=False)
    else:
        raw_for_norm = raw_reply or ""

    probe = normalize(raw_for_norm, 10**9, 10**9, coord_scale=0)
    max_coord = max(
        [v for r in probe["regions"] for v in r["bbox"]] or [0.0]
    )

    if declared_coords == "xy1000":
        unit = "frac" if max_coord <= 1.0 else ("xy1000" if max_coord <= 1000.0 else "px")
    elif declared_coords == "frac":
        unit = "frac" if max_coord <= 1.0 else ("xy1000" if max_coord <= 1000.0 else "px")
    else:
        unit = "xy1000" if max_coord <= 1000.0 else "px"

    norm_res = normalize(
        raw_for_norm,
        image_width,
        image_height,
        coord_scale=1.0 if unit == "frac" else (1000.0 if unit == "xy1000" else 0.0),
    )
    norm_res["unit"] = unit

    if unit == "px" and sent_size is not None and sent_size[0] > 0 and sent_size[1] > 0:
        fx = image_width / sent_size[0]
        fy = image_height / sent_size[1]
        scaled = []
        for r in norm_res["regions"]:
            a, b, c, d = r["bbox"]
            x1, x2 = sorted((a * fx, c * fx))
            y1, y2 = sorted((b * fy, d * fy))
            scaled.append(
                {
                    **r,
                    "bbox": [
                        round(max(0, min(image_width, x1))),
                        round(max(0, min(image_height, y1))),
                        round(max(0, min(image_width, x2))),
                        round(max(0, min(image_height, y2))),
                    ],
                }
            )
        return scaled, norm_res

    return norm_res["regions"], norm_res


def compute_wer_metrics(
    gt_by_page: dict[str, list[dict[str, Any]]],
    pred_by_page: dict[str, list[dict[str, Any]]],
    keys: list[str],
) -> dict[str, float]:
    """Compute normalized Region WER and Page WER using official text normalization."""
    region_wers: list[float] = []
    page_wers: list[float] = []

    for k in keys:
        gt = gt_by_page[k]
        pred = pred_by_page.get(k, [])
        matched, _, _ = kaggle_metric._greedy_match(gt, pred, threshold=0.5)

        for gi, pi in matched:
            if kaggle_metric._is_scorable(gt[gi]):
                rtype = gt[gi].get("type", "handwritten")
                gt_t = kaggle_metric._normalize_text(gt[gi].get("text", ""), rtype)
                pr_t = kaggle_metric._normalize_text(pred[pi].get("text", ""), rtype)
                gt_w = gt_t.split()
                pr_w = pr_t.split()
                if gt_w:
                    region_wers.append(_word_levenshtein(pr_w, gt_w) / len(gt_w))

        pred_drop = {pi for gi, pi in matched if not kaggle_metric._is_scorable(gt[gi])}
        gt_page = kaggle_metric._build_page_text(gt, normalize=True)
        pr_page = kaggle_metric._build_page_text(pred, normalize=True, drop_indices=pred_drop)
        gt_pw = gt_page.split()
        pr_pw = pr_page.split()
        if gt_pw:
            page_wers.append(_word_levenshtein(pr_pw, gt_pw) / len(gt_pw))

    return {
        "region_wer": float(sum(region_wers) / len(region_wers)) if region_wers else 1.0,
        "page_wer": float(sum(page_wers) / len(page_wers)) if page_wers else 1.0,
    }


def evaluate_predictions(
    gt_records: list[dict[str, Any]],
    pred_regions_by_page: dict[str, list[dict[str, Any]]],
    latencies_s: Optional[list[float]] = None,
    gpu_hourly_usd: float = 1.50,
    unparsed_pages: int = 0,
) -> dict[str, Any]:
    """Run full official RUKOPYS v1.1 evaluation + WER + per-source breakdown + cost/1k."""
    gt_by_page = {r["page_id"]: r["regions"] for r in gt_records}
    src_by_page = {r["page_id"]: r.get("source", "unknown") for r in gt_records}

    keys = sorted(k for k in gt_by_page if k in pred_regions_by_page)
    if not keys:
        raise ValueError("No overlapping page_ids between ground truth and predictions.")

    sol_df = pd.DataFrame(
        [{"image": k, "regions": json.dumps(gt_by_page[k], ensure_ascii=False)} for k in keys]
    )
    sub_df = pd.DataFrame(
        [{"image": k, "regions": json.dumps(pred_regions_by_page[k], ensure_ascii=False)} for k in keys]
    )
    det = kaggle_metric.score_detailed(sol_df, sub_df, "image")
    wer = compute_wer_metrics(gt_by_page, pred_regions_by_page, keys)

    by_source: dict[str, dict[str, float]] = {}
    grouped = defaultdict(list)
    for k in keys:
        grouped[src_by_page[k]].append(k)
    for src, skeys in sorted(grouped.items()):
        s_sol = pd.DataFrame(
            [{"image": k, "regions": json.dumps(gt_by_page[k], ensure_ascii=False)} for k in skeys]
        )
        s_sub = pd.DataFrame(
            [{"image": k, "regions": json.dumps(pred_regions_by_page[k], ensure_ascii=False)} for k in skeys]
        )
        sr = kaggle_metric.score_detailed(s_sol, s_sub, "image")
        sw = compute_wer_metrics(gt_by_page, pred_regions_by_page, skeys)
        by_source[src] = {
            "n_pages": len(skeys),
            "composite": sr["composite_score"],
            "det_f1": sr["detection_f1"],
            "region_cer": sr["region_cer"],
            "page_cer": sr["page_cer"],
            "page_wer": sw["page_wer"],
        }

    result: dict[str, Any] = {
        "n_pages_scored": len(keys),
        "n_pages_total": len(gt_by_page),
        "composite_score": det["composite_score"],
        "detection_f1": det["detection_f1"],
        "detection_precision": det["detection_precision"],
        "detection_recall": det["detection_recall"],
        "classification_accuracy": det["classification_accuracy"],
        "region_cer": det["region_cer"],
        "page_cer": det["page_cer"],
        "region_wer": wer["region_wer"],
        "page_wer": wer["page_wer"],
        "unparsed_pages": unparsed_pages,
        "by_source": by_source,
    }

    if latencies_s:
        mean_lat = statistics.mean(latencies_s)
        med_lat = statistics.median(latencies_s)
        est_usd_per_1k = (mean_lat * 1000.0 / 3600.0) * gpu_hourly_usd
        result["latency_mean_s"] = round(mean_lat, 3)
        result["latency_median_s"] = round(med_lat, 3)
        result["est_usd_per_1k_pages"] = round(est_usd_per_1k, 2)
        result["gpu_hourly_usd_assumed"] = gpu_hourly_usd

    return result


def print_eval_summary(metrics: dict[str, Any], label: str = "Model") -> None:
    print(f"\n==================== RUKOPYS EVAL: {label} ====================")
    print(f"  Pages scored      : {metrics['n_pages_scored']} / {metrics['n_pages_total']} (unparsed: {metrics['unparsed_pages']})")
    print(f"  Composite (v1.1)  : {metrics['composite_score']:.4f}")
    print(f"    Det F1 (0.15)   : {metrics['detection_f1']:.4f} (P={metrics['detection_precision']:.3f} R={metrics['detection_recall']:.3f})")
    print(f"    ClassAcc (0.05) : {metrics['classification_accuracy']:.4f}")
    print(f"    RegionCER (0.30): {metrics['region_cer']:.4f}  (RegionWER: {metrics['region_wer']:.4f})")
    print(f"    PageCER   (0.50): {metrics['page_cer']:.4f}  (PageWER:   {metrics['page_wer']:.4f})")
    if "est_usd_per_1k_pages" in metrics:
        print(
            f"  Throughput/Cost   : {metrics['latency_mean_s']:.2f}s/page mean "
            f"(median {metrics['latency_median_s']:.2f}s) -> ~${metrics['est_usd_per_1k_pages']:.2f}/1k pages "
            f"@ ${metrics['gpu_hourly_usd_assumed']:.2f}/hr GPU"
        )
    print("  Per-source composite:")
    for src, sm in metrics["by_source"].items():
        print(
            f"    {src:11s} (n={sm['n_pages']:3d}): comp={sm['composite']:.4f} "
            f"detF1={sm['det_f1']:.3f} regCER={sm['region_cer']:.3f} "
            f"pageCER={sm['page_cer']:.3f} pageWER={sm['page_wer']:.3f}"
        )
    print("  Leaderboard reference:")
    for name, kind, comp, rcer, pcer, cost in LEADERBOARD_BENCHMARKS[:5]:
        cstr = f"${cost:.2f}/1k" if cost is not None else "self-hosted"
        print(f"    {name:40s} comp={comp:.4f} regCER={rcer:.4f} pageCER={pcer:.4f} ({cstr})")
    print("================================================================\n")


def load_vlm_for_inference(
    model_id: str,
    adapter_path: Optional[str] = None,
    load_in_4bit: bool = False,
    min_pixels: int = 256 * 28 * 28,
    max_pixels: int = 1568 * 1568,
):
    """Load Qwen2.5-VL (or Qwen3.5-VL / AutoModelForImageTextToText) + optional LoRA adapter."""
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    quant_config = None
    if load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    processor = AutoProcessor.from_pretrained(
        adapter_path or model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        trust_remote_code=True,
    )

    model_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config

    model = None
    if "qwen2.5-vl" in model_id.lower() or "qwen2_5_vl" in model_id.lower():
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration

            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_kwargs)
        except Exception:
            model = None
    if model is None:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def run_gpu_evaluation(
    model_id: str,
    adapter_path: Optional[str],
    split: str,
    out_dir: Path,
    data_dir: Optional[str] = None,
    image_size: int = 1568,
    max_new_tokens: int = 4096,
    limit: Optional[int] = None,
    load_in_4bit: bool = False,
    gpu_hourly_usd: float = 1.50,
) -> dict[str, Any]:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    records = download_split(split=split, data_dir=data_dir, with_images=True)
    if limit is not None:
        records = records[:limit]

    model, processor = load_vlm_for_inference(
        model_id=model_id,
        adapter_path=adapter_path,
        load_in_4bit=load_in_4bit,
        max_pixels=image_size * image_size if image_size > 0 else 1568 * 1568,
    )

    preds_path = out_dir / f"preds_{split}.jsonl"
    pred_regions: dict[str, list[dict[str, Any]]] = {}
    latencies: list[float] = []
    unparsed = 0

    # Resume support if interrupted on Colab
    if preds_path.exists():
        for line in preds_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pred_regions[row["page_id"]] = row["regions"]
            if row.get("latency_s") is not None:
                latencies.append(row["latency_s"])
            if row.get("unparsed"):
                unparsed += 1
        print(f"Resumed {len(pred_regions)} completed pages from {preds_path}")

    with open(preds_path, "a", encoding="utf-8") as fh:
        for idx, rec in enumerate(records, 1):
            pid = rec["page_id"]
            if pid in pred_regions:
                continue

            img, sent_size = prepare_image(rec["image_path"], long_side=image_size)
            messages = build_chat_messages(img, target_json=None, prompt=RUKOPYS_PROMPT)
            try:
                text_prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                text_prompt = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )

            inputs = processor(text=[text_prompt], images=[img], return_tensors="pt").to(
                model.device
            )

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
            elapsed = time.perf_counter() - t0
            new_tokens = gen_ids[:, inputs["input_ids"].shape[1] :]
            raw_reply = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]

            regions, norm_info = parse_model_reply_to_px(
                raw_reply,
                image_width=rec["image_width"],
                image_height=rec["image_height"],
                sent_size=sent_size,
                declared_coords="xy1000",
            )
            is_unparsed = len(regions) == 0
            if is_unparsed:
                unparsed += 1
            pred_regions[pid] = regions
            latencies.append(elapsed)

            fh.write(
                json.dumps(
                    {
                        "page_id": pid,
                        "source": rec.get("source"),
                        "sent_size": list(sent_size),
                        "latency_s": round(elapsed, 3),
                        "unparsed": is_unparsed,
                        "repaired": norm_info["repaired"],
                        "raw": raw_reply,
                        "regions": regions,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fh.flush()
            if idx % 10 == 0 or idx == len(records):
                print(
                    f"[{idx:3d}/{len(records)}] {pid} ({rec.get('source')}) "
                    f"regions={len(regions):2d} time={elapsed:.2f}s"
                )

    metrics = evaluate_predictions(
        gt_records=records,
        pred_regions_by_page=pred_regions,
        latencies_s=latencies,
        gpu_hourly_usd=gpu_hourly_usd,
        unparsed_pages=unparsed,
    )
    (out_dir / f"metrics_{split}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Also write official Kaggle submission CSV format
    sub_df = pd.DataFrame(
        [
            {"image": r["page_id"], "regions": json.dumps(pred_regions.get(r["page_id"], []), ensure_ascii=False)}
            for r in records
        ]
    )
    sub_df.to_csv(out_dir / f"submission_{split}.csv", index=False)
    print_eval_summary(metrics, label=f"{model_id} ({split})")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a VLM or saved predictions on RUKOPYS")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="HF base model ID")
    ap.add_argument("--adapter", default=None, help="Optional LoRA adapter checkpoint directory")
    ap.add_argument("--predictions", default=None, help="Offline JSONL predictions file to re-score (no GPU)")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    ap.add_argument("--data-dir", default=None, help="Optional local RUKOPYS mirror")
    ap.add_argument("--out-dir", default="/content/out/rukopys-eval")
    ap.add_argument("--image-size", type=int, default=1568)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only first N pages")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--gpu-hourly-usd", type=float, default=1.50, help="Assumed self-hosted GPU $/hr for $/1k pages")
    args = ap.parse_args()

    if args.predictions:
        records = download_split(split=args.split, data_dir=args.data_dir, with_images=False)
        if args.limit is not None:
            records = records[: args.limit]
        pred_map: dict[str, list[dict[str, Any]]] = {}
        latencies: list[float] = []
        unparsed = 0
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pred_map[row["page_id"]] = row["regions"]
            if row.get("latency_s") is not None:
                latencies.append(row["latency_s"])
            if row.get("unparsed"):
                unparsed += 1
        metrics = evaluate_predictions(
            records,
            pred_map,
            latencies_s=latencies or None,
            gpu_hourly_usd=args.gpu_hourly_usd,
            unparsed_pages=unparsed,
        )
        print_eval_summary(metrics, label=f"Offline ({Path(args.predictions).name})")
        return

    run_gpu_evaluation(
        model_id=args.model,
        adapter_path=args.adapter,
        split=args.split,
        out_dir=Path(args.out_dir),
        data_dir=args.data_dir,
        image_size=args.image_size,
        max_new_tokens=args.max_new_tokens,
        limit=args.limit,
        load_in_4bit=args.load_in_4bit,
        gpu_hourly_usd=args.gpu_hourly_usd,
    )


if __name__ == "__main__":
    main()
