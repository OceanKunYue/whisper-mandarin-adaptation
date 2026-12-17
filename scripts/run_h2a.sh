#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_MODEL="${BASE_MODEL:-openai/whisper-large-v3-turbo}"

cd "$PROJECT_ROOT"
mkdir -p exp logs

exec "$PYTHON_BIN" -u -m reproduction.training.train_lora_context_h2 \
  --model "$BASE_MODEL" \
  --train-manifest "${H2_TRAIN_MANIFEST:-data/h2/h2_train_aishell60k_cv26.jsonl}" \
  --dev-manifest "${H2_DEV_MANIFEST:-data/h2/h2_dev_aishell1k_cv1k.jsonl}" \
  --out "${H2_OUT:-exp/lora_homophone_context_h2_a}" \
  --epochs 1 \
  --batch-size 2 \
  --eval-batch-size 2 \
  --grad-accum 8 \
  --lr 5e-5 \
  --r 32 \
  --alpha 16 \
  --warmup-ratio 0.05 \
  --eval-steps 1000 \
  --save-total-limit 2 \
  --seed 20260909
