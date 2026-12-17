#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_MODEL="${BASE_MODEL:-openai/whisper-large-v3-turbo}"
ADAPTER="${ADAPTER:?set ADAPTER to the LoRA adapter directory}"
MODEL_TAG="${MODEL_TAG:?set MODEL_TAG, for example h3a_h2}"
STRESS_MANIFEST="${STRESS_MANIFEST:-data/eval_aishell_dev_stress_nospeech.jsonl}"

cd "$PROJECT_ROOT"
mkdir -p data/paper_eval logs

command=("$PYTHON_BIN" -u -m reproduction.evaluation.eval_no_speech_prob \
  --manifest "$STRESS_MANIFEST" \
  --model "$BASE_MODEL" \
  --adapter "$ADAPTER" \
  --project-root "$PROJECT_ROOT" \
  --device "${DEVICE:-cuda}" \
  --out "data/paper_eval/aishell_dev_stress_${MODEL_TAG}_raw.jsonl")
if [[ "${RESUME:-0}" == "1" ]]; then
  command+=(--resume)
fi
exec "${command[@]}"
