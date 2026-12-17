#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_MODEL="${BASE_MODEL:-openai/whisper-large-v3-turbo}"

cd "$PROJECT_ROOT"
mkdir -p exp logs

exec "$PYTHON_BIN" -u -m reproduction.training.train_lora_h3 \
  --model "$BASE_MODEL" \
  --train-manifest "${NOALI_TRAIN_MANIFEST:-data/h3/h3a_noali_train_aishell30301_cv29699.jsonl}" \
  --dev-manifest "${NOALI_DEV_MANIFEST:-data/h3/h3a_noali_dev_aishell_cv.jsonl}" \
  --resume-adapter "${H2_ADAPTER:-exp/lora_homophone_context_h2_a/adapter}" \
  --out "${NOALI_OUT:-exp/lora_h3a_noali_h2_s1000_unique}" \
  --max-steps 1000 \
  --eval-steps 200 \
  --batch-size 2 \
  --eval-batch-size 2 \
  --grad-accum 8 \
  --lr 1e-5 \
  --warmup-ratio 0.05 \
  --lr-scheduler-type cosine \
  --save-total-limit 5 \
  --seed 20260911
