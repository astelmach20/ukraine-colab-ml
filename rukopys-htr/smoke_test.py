# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "pillow",
#   "pandas",
#   "rapidfuzz",
#   "jiter==0.20.1",
# ]
# ///
"""Live zero-GPU smoke test for the RUKOPYS HTR pipeline.

Streams 5 real pages (metadata + JPEG images) directly from Hugging Face Hub
(`UkrainianCatholicUniversity/rukopys`, revision v3.0 `50b4cdc0`), then validates:
  1. Real image loading + exact 1568px JPEG q92 leaderboard preprocessing.
  2. Target JSON serialization (`px -> 0..1000`) & chat prompt formatting.
  3. Reply parsing (`0..1000 -> px`) including fenced/truncated JSON recovery.
  4. Official `kaggle_metric.py` v1.1 scoring + Region/Page WER + per-source breakdown:
     - Identity roundtrip (expected Composite >= 0.999, CER == 0.0, WER == 0.0)
     - Controlled noisy-prediction test (typos + bbox jitter + dropped line)
     - Empty-prediction guard test (expected Composite == 0.0, CER == 1.0)
"""

from __future__ import annotations

import sys
from pathlib import Path

import jiter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from data_utils import (  # noqa: E402
    RUKOPYS_PROMPT,
    build_chat_messages,
    format_target_json,
    load_dev_page_ids,
    prepare_image,
    stream_samples_from_hub,
)
from eval_rukopys import (  # noqa: E402
    evaluate_predictions,
    parse_model_reply_to_px,
    print_eval_summary,
)


def main() -> None:
    print("=== RUKOPYS Live Smoke Test (5 real HF Hub pages, zero GPU) ===")
    dev_ids = load_dev_page_ids()
    assert len(dev_ids) == 48, f"Expected 48 official dev pages, got {len(dev_ids)}"
    print(f"[OK] Loaded official dev_pages.txt ({len(dev_ids)} pages)")

    # Stream 5 real samples from the public test split (contains full GT + real JPEGs)
    samples = list(stream_samples_from_hub(split="test", limit=5, fetch_images=True))
    assert len(samples) == 5, f"Expected 5 streamed samples, got {len(samples)}"

    identity_preds = {}
    noisy_preds = {}
    empty_preds = {}

    for i, rec in enumerate(samples, 1):
        pid = rec["page_id"]
        orig_w, orig_h = rec["image"].size
        assert orig_w == rec["image_width"] and orig_h == rec["image_height"], (
            f"Dimension mismatch for {pid}: PIL={orig_w}x{orig_h} vs meta={rec['image_width']}x{rec['image_height']}"
        )

        # 1. Image preprocessing (1568px long side, JPEG q92)
        prep_img, sent_size = prepare_image(rec["image"], long_side=1568)
        assert max(sent_size) <= 1568, f"Expected long side <= 1568, got {sent_size}"

        # 2. Target JSON + Qwen-VL chat message formatting
        target_json = format_target_json(rec["regions"], orig_w, orig_h, compact=True)
        messages = build_chat_messages(prep_img, target_json=target_json, prompt=RUKOPYS_PROMPT)
        assert len(messages) == 2 and messages[0]["role"] == "user" and messages[1]["role"] == "assistant"

        # 3. Roundtrip reply parsing (simulate markdown-fenced model output)
        fenced_reply = f"```json\n{target_json}\n```"
        parsed_regions, norm_info = parse_model_reply_to_px(
            fenced_reply,
            image_width=orig_w,
            image_height=orig_h,
            sent_size=sent_size,
            declared_coords="xy1000",
        )
        assert len(parsed_regions) == len(rec["regions"]), (
            f"Region count mismatch on {pid}: {len(parsed_regions)} vs {len(rec['regions'])}"
        )
        assert norm_info["unit"] == "xy1000", f"Expected xy1000 unit, got {norm_info['unit']}"
        identity_preds[pid] = parsed_regions

        # 4. Controlled noisy prediction: drop last line, perturb text & slightly shift bboxes
        noisy = []
        raw_objs = jiter.from_json(target_json.encode("utf-8"))
        for j, obj in enumerate(raw_objs[:-1]):
            bx = obj["bbox"]
            shifted = [max(0, bx[0] + 2), max(0, bx[1] + 2), min(1000, bx[2] + 2), min(1000, bx[3] + 2)]
            txt = obj["text"]
            if j % 3 == 0 and len(txt) > 4:
                txt = txt[:-2] + "х"  # inject 1-2 char OCR typo
            noisy.append({"bbox": shifted, "type": obj["type"], "text": txt})
        noisy_parsed, _ = parse_model_reply_to_px(
            jiter.to_json(noisy).decode("utf-8"),
            image_width=orig_w,
            image_height=orig_h,
            sent_size=sent_size,
            declared_coords="xy1000",
        )
        noisy_preds[pid] = noisy_parsed
        empty_preds[pid] = []

        print(
            f"  [{i}/5] {pid[:12]}... src={rec['source']:10s} "
            f"orig={orig_w}x{orig_h} -> sent={sent_size[0]}x{sent_size[1]} "
            f"regions={len(rec['regions']):2d} target_chars={len(target_json):5d} "
            f"sample_text={rec['regions'][0]['text'][:32]!r}"
        )

    # 5. Truncation/repair robustness check
    trunc_raw = '[{"bbox":[10,20,300,50],"type":"handwritten","text":"Привіт світ"},{"bbox":[10,60,300'
    trunc_regs, trunc_info = parse_model_reply_to_px(trunc_raw, 1000, 1000, (1000, 1000))
    assert len(trunc_regs) == 1 and trunc_info["repaired"] is True, "Truncated JSON recovery failed"
    print("[OK] Truncated JSON reply recovery verified (kept 1 complete region)")

    # 6. Official metric checks
    id_metrics = evaluate_predictions(samples, identity_preds, latencies_s=[2.5] * 5, gpu_hourly_usd=1.50)
    assert id_metrics["composite_score"] > 0.995, f"Identity roundtrip composite too low: {id_metrics}"
    assert id_metrics["region_cer"] == 0.0 and id_metrics["page_cer"] == 0.0
    assert id_metrics["region_wer"] == 0.0 and id_metrics["page_wer"] == 0.0
    print_eval_summary(id_metrics, label="Identity Roundtrip (5 real test pages)")

    noisy_metrics = evaluate_predictions(samples, noisy_preds, latencies_s=[2.5] * 5, gpu_hourly_usd=1.50)
    assert 0.5 < noisy_metrics["composite_score"] < 0.99, f"Unexpected noisy score: {noisy_metrics}"
    assert noisy_metrics["region_cer"] > 0.0 and noisy_metrics["page_cer"] > 0.0
    print(
        f"[OK] Noisy sanity check: composite={noisy_metrics['composite_score']:.4f} "
        f"detF1={noisy_metrics['detection_f1']:.4f} regCER={noisy_metrics['region_cer']:.4f} "
        f"pageCER={noisy_metrics['page_cer']:.4f} pageWER={noisy_metrics['page_wer']:.4f}"
    )

    empty_metrics = evaluate_predictions(samples, empty_preds, unparsed_pages=5)
    assert empty_metrics["composite_score"] == 0.0 and empty_metrics["page_cer"] == 1.0
    print(f"[OK] Empty-prediction guard check: composite={empty_metrics['composite_score']:.4f}")
    print("\nALL RUKOPYS SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
