#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_MODEL="${BASE_MODEL:-openai/whisper-large-v3-turbo}"

cd "$PROJECT_ROOT"
mkdir -p exp logs

exec "$PYTHON_BIN" -u -m reproduction.training.train_lora_h3 \
  --model "$BASE_MODEL" \
  --train-manifest "${H3_TRAIN_MANIFEST:-data/h3/h3a_train_ali25_cv40_aishell35.jsonl}" \
  --dev-manifest "${H3_DEV_MANIFEST:-data/h3/h3a_dev_ali_cv_aishell.jsonl}" \
  --resume-adapter "${H2_ADAPTER:-exp/lora_homophone_context_h2_a/adapter}" \
  --out "${H3_OUT:-exp/lora_h3a_h2_s1000}" \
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
