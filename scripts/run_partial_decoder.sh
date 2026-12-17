#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-data/hf-cache}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
python_bin="${PYTHON_BIN:-python3}"
trainer=(-m reproduction.training.train_single_stage)
if [[ -n "${PARTIAL_TRAINER:-}" ]]; then
  trainer=("$PARTIAL_TRAINER")
fi
mode="${1:?use preflight, smoke, or train}"
out="${PARTIAL_OUT:-exp/partial_decoder_${mode}_seed20260911}"
common=(--partial-decoder --seed 20260911 --batch-size 2 --grad-accum 8 --save-total-limit "${PARTIAL_SAVE_LIMIT:-2}")
s1=(--train-manifest data/h2/h2_train_aishell60k_cv26.jsonl --dev-manifest data/h2/h2_dev_aishell1k_cv1k.jsonl)
s2=(--train-manifest data/h3/h3a_train_ali25_cv40_aishell35.jsonl --dev-manifest data/h3/h3a_dev_ali_cv_aishell.jsonl)
case "$mode" in
  preflight)
    "$python_bin" "${trainer[@]}" "${common[@]}" "${s1[@]}" --out "$out/stage1" --preflight
    "$python_bin" "${trainer[@]}" "${common[@]}" "${s2[@]}" --out "$out/stage2" --preflight
    exit 0
    ;;
  smoke)
    steps1=5 steps2=5 interval1=5 interval2=5
    limits=(--limit-train 80 --limit-dev 12)
    ;;
  train)
    steps1=4000 steps2=800 interval1=500 interval2=200
    limits=()
    ;;
  *) exit 2 ;;
esac
resume=()
if [[ -n "${PARTIAL_RESUME_STAGE1:-}" ]]; then
  [[ "$mode" == train && ! -e "$out/stage1/model" && ! -e "$out/stage2" ]]
  for file in model.safetensors trainer_state.json optimizer.pt scheduler.pt rng_state.pth scaler.pt; do
    test -s "$PARTIAL_RESUME_STAGE1/$file"
  done
  resume=(--resume-checkpoint "$PARTIAL_RESUME_STAGE1")
else
  test ! -e "$out"
fi
"$python_bin" -u "${trainer[@]}" "${common[@]}" "${s1[@]}" "${limits[@]}" \
  "${resume[@]}" --out "$out/stage1" --max-steps "$steps1" --eval-steps "$interval1" --lr 5e-5
"$python_bin" -u "${trainer[@]}" "${common[@]}" "${s2[@]}" "${limits[@]}" \
  --model "$out/stage1/model" --out "$out/stage2" --max-steps "$steps2" --eval-steps "$interval2" --lr 1e-5
if [[ "$mode" == train ]]; then
  # eval_public.sh requires a nonempty value; the evaluator strips whitespace.
  export PYTHON_BIN="$python_bin" BASE_MODEL="$out/stage2/model" ADAPTER=" "
  export MODEL_TAG=partial_decoder_seed20260911
  export AISHELL_WAV_ROOT=data/aishell-1/data_aishell/wav/test
  export AISHELL_TRANSCRIPT=data/aishell-1/data_aishell/transcript/aishell_transcript_v0.8.txt
  export CV_TEST_MANIFEST=data/eval_common_voice_zhcn_test/common_voice_zhcn_test.jsonl
  export WENET_NET_MANIFEST=data/wenetspeech_eval/prepared/test_net.jsonl
  export WENET_MEETING_MANIFEST=data/wenetspeech_eval/prepared/test_meeting.jsonl
  bash scripts/eval_public.sh
fi
