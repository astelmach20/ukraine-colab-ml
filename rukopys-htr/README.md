# RUKOPYS Ukrainian Handwritten & Archival OCR Pipeline

Ready-to-run Google Colab GPU training and official evaluation pipeline for [`UkrainianCatholicUniversity/rukopys`](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys) (v3.0, revision `50b4cdc0`).

## Files
- `train_rukopys.py` — Qwen2.5-VL-7B/3B (or Qwen3.5-4B) bf16 LoRA / 4-bit QLoRA trainer with assistant-only loss masking, gradient checkpointing, cosine LR, optional silver curriculum, Drive/local checkpointing.
- `eval_rukopys.py` — End-to-end GPU inference + official `kaggle_metric.py` v1.1 scoring (`Composite`, `DetF1`, `ClassAcc`, `RegionCER`, `PageCER`) + normalized `RegionWER`/`PageWER` + per-source breakdown + self-hosted `$/1k pages` Pareto estimate.
- `data_utils.py` — Exact 1568px JPEG q92 leaderboard image prep, `0..1000` normalized bbox serialization, HF Hub streaming & full split loader.
- `kaggle_metric.py`, `rukopys_normalize.py`, `dev_pages.txt` — Vendored directly from [`UkrainianCatholicUniversity/rukopys-eval`](https://huggingface.co/UkrainianCatholicUniversity/rukopys-eval) (CC BY 4.0).
- `smoke_test.py` — Live zero-GPU test streaming 5 real pages from HF Hub.

## Colab Commands (when ready to run)
```bash
# 1. Install deps in Colab session
colab new -s rukopys --gpu A100
colab upload -s rukopys /tmp/ukraine-ml/rukopys-htr /content/rukopys-htr
echo 'pip install -q -r /content/rukopys-htr/requirements.txt' | colab exec -s rukopys

# 2. Fast GT-only bf16 LoRA run (~55 min on A100 / ~40 min on G4)
colab exec -s rukopys -- python /content/rukopys-htr/train_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct --epochs 4 --image-size 1568 \
  --annotator-repeat 2 --out-dir /content/out/rukopys-qwen25vl-7b

# 3. Full test-set official evaluation (382 pages, ~15-20 min on A100)
colab exec -s rukopys -- python /content/rukopys-htr/eval_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --adapter /content/out/rukopys-qwen25vl-7b/best_adapter \
  --split test --out-dir /content/out/rukopys-qwen25vl-7b/eval_test

# 4. Leaderboard-pushing Silver + GT run (G4 96GB / A100 80GB, ~2.5-3.5 hrs)
colab exec -s rukopys -- python /content/rukopys-htr/train_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct --include-silver --silver-max-samples 3000 \
  --annotator-repeat 2 --epochs 3 --image-size 1568
```
