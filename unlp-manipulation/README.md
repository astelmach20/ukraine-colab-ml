# UNLP 2025 Ukrainian/Russian Telegram Manipulation & Span Detector

Ready-to-run Google Colab GPU training, evaluation, and optional Phase-2 LLM teacher distillation pipeline for the official [UNLP 2025 Shared Task](https://github.com/unlp-workshop/unlp-2025-shared-task) (3,822 train posts; 1,911 Public + 3,824 Private test posts; 10 manipulation techniques + character-offset `trigger_words`).

## Files
- `model.py` — Joint multi-task `UNLPJointModel` (`microsoft/mdeberta-v3-base` or `FacebookAI/xlm-roberta-large`) with WeightedLayerPooling, Attention+Mean pooling, 5x Multi-Sample Dropout, Asymmetric Loss / Class-Balanced Focal BCE, auxiliary binary manipulative head, BIO/binary span tagging head, and KD distillation loss.
- `train_unlp.py` — Multi-label stratified 5-fold CV trainer with differential LRs, cosine schedule, bf16/fp16 autocast, OOF per-class threshold tuning + span threshold tuning, and Drive/local checkpointing.
- `eval_unlp.py` — Evaluates K-fold ensemble on Public / Private / Full test sets, prints leaderboard comparison, and exports official Kaggle submission CSVs.
- `distill_teacher.py` — Optional Phase-2 teacher generator (`lapa-llm/lapa-v0.1.3-instruct` or `google/gemma-3-12b-it`) producing soft 10-class probabilities + verified trigger spans.
- `data_utils.py`, `metrics.py`, `smoke_test.py` — Auto-downloader, exact offset alignment, official Macro-F1 + Char-Span/Word-Token/SemEval Span-F1 evaluators, and zero-GPU live smoke test.

## Colab Commands (when ready to run)
```bash
# 1. Fast ~20-min baseline on L4 or A100 (mDeBERTa-v3-base, 5-fold CV)
colab new -s unlp --gpu L4
colab upload -s unlp /tmp/ukraine-ml/unlp-manipulation /content/unlp-manipulation
echo 'pip install -q -r /content/unlp-manipulation/requirements.txt' | colab exec -s unlp
colab exec -s unlp -- python /content/unlp-manipulation/train_unlp.py \
  --model microsoft/mdeberta-v3-base --folds 5 --epochs 5 \
  --out-dir /content/out/unlp-mdeberta-5fold

# 2. Evaluate ensemble on official Public & Private test sets
colab exec -s unlp -- python /content/unlp-manipulation/eval_unlp.py \
  --checkpoint-dir /content/out/unlp-mdeberta-5fold

# 3. High-accuracy XLM-RoBERTa-large + optional Phase-2 Lapa-12B distillation (A100/G4)
colab exec -s unlp -- python /content/unlp-manipulation/distill_teacher.py \
  --teacher-model lapa-llm/lapa-v0.1.3-instruct --out-file /content/out/unlp-teacher/teacher_soft_train.parquet
colab exec -s unlp -- python /content/unlp-manipulation/train_unlp.py \
  --model FacebookAI/xlm-roberta-large --folds 5 --epochs 5 --batch-size 8 --grad-accum 2 \
  --lr 1.5e-5 --grad-ckpt --teacher-preds /content/out/unlp-teacher/teacher_soft_train.parquet \
  --distill-alpha 0.30 --out-dir /content/out/unlp-xlmr-large-distilled
```
