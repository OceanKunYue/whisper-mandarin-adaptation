#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BASE_MODEL="${BASE_MODEL:-openai/whisper-large-v3-turbo}"
ADAPTER="${ADAPTER:?set ADAPTER to the LoRA adapter directory}"
MODEL_TAG="${MODEL_TAG:?set MODEL_TAG, for example h3a_h2}"

AISHELL_WAV_ROOT="${AISHELL_WAV_ROOT:?set AISHELL_WAV_ROOT}"
AISHELL_TRANSCRIPT="${AISHELL_TRANSCRIPT:?set AISHELL_TRANSCRIPT}"
CV_TEST_MANIFEST="${CV_TEST_MANIFEST:?set CV_TEST_MANIFEST}"
WENET_NET_MANIFEST="${WENET_NET_MANIFEST:?set WENET_NET_MANIFEST}"
WENET_MEETING_MANIFEST="${WENET_MEETING_MANIFEST:?set WENET_MEETING_MANIFEST}"
FLEURS_TEST_MANIFEST="${FLEURS_TEST_MANIFEST:-}"

cd "$PROJECT_ROOT"
mkdir -p data/paper_eval logs

"$PYTHON_BIN" -u -m reproduction.evaluation.eval_aishell_lora \
  --adapter "$ADAPTER" --base "$BASE_MODEL" \
  --wav-root "$AISHELL_WAV_ROOT" --transcript "$AISHELL_TRANSCRIPT" \
  --out "data/paper_eval/aishell1_test_${MODEL_TAG}_whisper_basic_char.jsonl"

"$PYTHON_BIN" -u -m reproduction.evaluation.eval_aishell_lora \
  --adapter "$ADAPTER" --base "$BASE_MODEL" \
  --from-jsonl "$CV_TEST_MANIFEST" \
  --out "data/paper_eval/common_voice_test_${MODEL_TAG}_whisper_basic_char.jsonl"

"$PYTHON_BIN" -u -m reproduction.evaluation.eval_aishell_lora \
  --adapter "$ADAPTER" --base "$BASE_MODEL" \
  --from-jsonl "$WENET_NET_MANIFEST" \
  --out "data/paper_eval/wenetspeech_test_net_${MODEL_TAG}_whisper_basic_char.jsonl"

"$PYTHON_BIN" -u -m reproduction.evaluation.eval_aishell_lora \
  --adapter "$ADAPTER" --base "$BASE_MODEL" \
  --from-jsonl "$WENET_MEETING_MANIFEST" \
  --out "data/paper_eval/wenetspeech_test_meeting_${MODEL_TAG}_whisper_basic_char.jsonl"

if [[ -n "$FLEURS_TEST_MANIFEST" ]]; then
  "$PYTHON_BIN" -u -m reproduction.evaluation.eval_aishell_lora \
    --adapter "$ADAPTER" --base "$BASE_MODEL" \
    --from-jsonl "$FLEURS_TEST_MANIFEST" \
    --out "data/paper_eval/fleurs_test_${MODEL_TAG}_whisper_basic_char.jsonl"
fi
