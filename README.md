# Ukraine OSINT, NLP & Archival OCR — Colab ML Pipelines

Export-clean Google Colab GPU training, evaluation, and benchmarking pipelines for three Ukrainian OSINT/NLP/OCR tracks, alongside a companion live multi-modal maritime OSINT dataset:

- **Companion Dataset Repo:** [`astelmach20/shadow-fleet-multimodal-events`](https://github.com/astelmach20/shadow-fleet-multimodal-events) — Open multi-modal event dataset & reproducible pipeline joining OpenSanctions sanctioned/shadow-fleet vessels (`ua_war_sanctions` + `maritime`), SkyTruth Cerulean Sentinel-1 SAR potential oil-slick detections, and Planetary Computer / Element84 Sentinel-1 & Sentinel-2 STAC imagery metadata.

---

## Tracks in This Repository

| Directory | Task & Benchmark | Highlights |
|---|---|---|
| [`rukopys-htr/`](rukopys-htr/) | **UCU RUKOPYS Archival Ukrainian HTR** ([`UkrainianCatholicUniversity/rukopys`](https://huggingface.co/datasets/UkrainianCatholicUniversity/rukopys) v3.0) | Qwen2.5-VL-7B/3B (or Qwen3.5-4B) bf16 LoRA / 4-bit QLoRA trainer with assistant-only loss masking, 1568px JPEG q92 prep, optional silver curriculum, vendored official `kaggle_metric.py` v1.1 (`Composite`, `DetF1`, `ClassAcc`, `RegionCER`, `PageCER`), and zero-GPU live smoke test. |
| [`unlp-manipulation/`](unlp-manipulation/) | **UNLP 2025 Telegram Manipulation & Span Detection** ([UNLP 2025 Shared Task](https://github.com/unlp-workshop/unlp-2025-shared-task)) | Joint multi-task `UNLPJointModel` (`mDeBERTa-v3-base` / `XLM-RoBERTa-large`) for 10 manipulation techniques + character-offset trigger spans, 5-fold multi-label stratified CV with OOF per-class & span threshold tuning, optional Phase-2 LLM teacher distillation (`lapa-v0.1.3-instruct` / `gemma-3-12b-it`), and Kaggle submission exporter. |
| [`name-bench-cyrillic/`](name-bench-cyrillic/) | **OpenSanctions Cyrillic/CIS Entity Resolution Benchmark (`cyrillic_cis`)** (`opensanctions/nomenklatura/contrib/name_bench`) | 400 deterministic-ID-verified pairs (200 positives sharing exact `INN`/`OGRN`/`IMO`, 200 hard negatives with disjoint IDs & DOBs) built 100% verbatim from 6 public OpenSanctions bulk FtM feeds, plus `logicv2` vs. `levenshtein` evaluation results uncovering 6 concrete matcher failure modes. |

---

## Quick Start with Google Colab CLI (`colab`)

Install or clone this repo locally, then upload individual tracks to a Colab GPU runtime using [`google-colab-cli`](https://github.com/googlecolab/colab-cli) (`colab`):

```bash
git clone https://github.com/astelmach20/ukraine-colab-ml.git
cd ukraine-colab-ml
```

### 1. RUKOPYS Archival Ukrainian HTR (`rukopys-htr/`)

See [`rukopys-htr/README.md`](rukopys-htr/README.md) for full details.

```bash
# Provision GPU runtime & upload track
colab new -s rukopys --gpu A100
colab upload -s rukopys ./rukopys-htr /content/rukopys-htr
echo 'pip install -q -r /content/rukopys-htr/requirements.txt' | colab exec -s rukopys

# Zero-GPU / quick live streaming smoke test (5 real pages from HF Hub)
colab exec -s rukopys -- python /content/rukopys-htr/smoke_test.py

# Fast GT-only bf16 LoRA run (~55 min on A100 / ~40 min on G4)
colab exec -s rukopys -- python /content/rukopys-htr/train_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct --epochs 4 --image-size 1568 \
  --annotator-repeat 2 --out-dir /content/out/rukopys-qwen25vl-7b

# Full test-set official evaluation (382 pages, ~15-20 min on A100)
colab exec -s rukopys -- python /content/rukopys-htr/eval_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --adapter /content/out/rukopys-qwen25vl-7b/best_adapter \
  --split test --out-dir /content/out/rukopys-qwen25vl-7b/eval_test

# Leaderboard-pushing Silver + GT curriculum run (G4 96GB / A100 80GB, ~2.5-3.5 hrs)
colab exec -s rukopys -- python /content/rukopys-htr/train_rukopys.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct --include-silver --silver-max-samples 3000 \
  --annotator-repeat 2 --epochs 3 --image-size 1568

# Tear down session when done
colab stop -s rukopys
```

### 2. UNLP 2025 Telegram Manipulation & Span Detection (`unlp-manipulation/`)

See [`unlp-manipulation/README.md`](unlp-manipulation/README.md) for full details. Official dataset files are auto-downloaded by `data_utils.py` on first run.

```bash
# Provision GPU runtime & upload track
colab new -s unlp --gpu L4
colab upload -s unlp ./unlp-manipulation /content/unlp-manipulation
echo 'pip install -q -r /content/unlp-manipulation/requirements.txt' | colab exec -s unlp

# Fast ~20-min 5-fold baseline (mDeBERTa-v3-base)
colab exec -s unlp -- python /content/unlp-manipulation/train_unlp.py \
  --model microsoft/mdeberta-v3-base --folds 5 --epochs 5 \
  --out-dir /content/out/unlp-mdeberta-5fold

# Evaluate 5-fold ensemble on official Public & Private test sets
colab exec -s unlp -- python /content/unlp-manipulation/eval_unlp.py \
  --checkpoint-dir /content/out/unlp-mdeberta-5fold

# High-accuracy XLM-RoBERTa-large + optional Phase-2 Lapa-12B teacher distillation (A100/G4)
colab exec -s unlp -- python /content/unlp-manipulation/distill_teacher.py \
  --teacher-model lapa-llm/lapa-v0.1.3-instruct \
  --out-file /content/out/unlp-teacher/teacher_soft_train.parquet
colab exec -s unlp -- python /content/unlp-manipulation/train_unlp.py \
  --model FacebookAI/xlm-roberta-large --folds 5 --epochs 5 --batch-size 8 --grad-accum 2 \
  --lr 1.5e-5 --grad-ckpt --teacher-preds /content/out/unlp-teacher/teacher_soft_train.parquet \
  --distill-alpha 0.30 --out-dir /content/out/unlp-xlmr-large-distilled

# Tear down session when done
colab stop -s unlp
```

### 3. OpenSanctions Cyrillic/CIS Entity Resolution Benchmark (`name-bench-cyrillic/`)

See [`name-bench-cyrillic/README.md`](name-bench-cyrillic/README.md) for full provenance, schema compatibility with `opensanctions/nomenklatura/contrib/name_bench/cases.csv`, and `logic-v2` failure-mode analysis.

- Pre-built 400-pair benchmark (`cases.csv`), audit trail (`provenance.json`), and evaluation outputs (`results/`) are included directly in this repo.
- Raw OpenSanctions bulk `.ftm.json` feeds (~266 MB) are excluded from git; fetch them from `https://data.opensanctions.org/datasets/latest/<dataset>/entities.ftm.json` into `name-bench-cyrillic/data/` to re-run `build_benchmark.py`.

```bash
# Re-evaluate against nomenklatura logic-v2 locally (CPU-only)
python name-bench-cyrillic/evaluate.py --top 15
```

---

## Companion Maritime OSINT Dataset

For the live 2026 Russian shadow-fleet multi-modal event dataset (2,976 vessels, 574 Cerulean SAR potential slick polygons, 126 STAC-enriched candidate event rows, and reproducible `uv run build_dataset.py` pipeline), see:

- [`astelmach20/shadow-fleet-multimodal-events`](https://github.com/astelmach20/shadow-fleet-multimodal-events)
