# Mandarin meeting adaptation with Whisper

Code and experiment artifacts for *Progressive Low-Rank Adaptation of Whisper for Mandarin Meeting Speech: Recognition and Representation Analysis*.

## What you can reproduce

- Inspect the reported aggregate results in [results/](results/) and run the CPU release check below.
- Rerun the training and evaluation workflows with locally prepared manifests and the appropriate model checkpoints.
- Recompute meeting-cluster intervals from aligned predictions and the original utterance-to-meeting mapping.

The package includes code, experiment settings, and aggregate tables. [Recovered artifacts](artifacts/README.md) include ordered sample IDs, adapter checksums, and fixed-update CER counts. The package also contains reconstructed meeting groups and single-stage edit counts. Exact reruns still depend on identifying the original bootstrap seed and draw order. [FILES.txt](FILES.txt) lists every tracked release file.

```bash
python scripts/check_release.py
```

## Contents

| Location | Contents |
| --- | --- |
| `reproduction/data_prep/` | Corpus preparation and mixture construction |
| `reproduction/training/` | General adaptation, progressive continuation, single-stage and partial-decoder training |
| `reproduction/evaluation/` | Decoding, normalization, CER and robustness scoring |
| `reproduction/analysis/` | Meeting-cluster statistics, low-rank updates and activation diagnostics |
| `scripts/`, `configs/` | Shell launchers and experiment settings |
| `results/` | Manuscript Tables 2–13 and A.1–A.2 as CSV, plus the three headline paired comparisons |

Run the commands from the repository root. Use `python -m reproduction.<category>.<module> --help` for module options.

| Paper comparison | Entry points | Reported values |
| --- | --- | --- |
| Fixed Stage 2 update 800 | `scripts/run_h3a_full.sh`, `scripts/run_h3a_noali.sh`, then `scripts/eval_public.sh` with the update-800 adapters | `results/meeting_comparisons.csv` |
| Single-stage mixtures | `reproduction.training.train_single_stage`, then `scripts/eval_public.sh` for each selected adapter | `results/table_a1.csv`, `results/table_a2.csv`, `results/meeting_comparisons.csv` |
| Meeting-cluster paired inference | `reproduction.analysis.meeting_cluster_bootstrap` | [Table 6](results/table_06.csv), [full-precision recomputation](results/meeting_comparisons_recomputed.csv) |

## Environment and data

Install FFmpeg, use Python 3.12, and install a PyTorch build compatible with your GPU. The manuscript reports PyTorch 2.5.1 for the original experiments. Then run `python -m pip install -r requirements.txt`. Training and normal GPU evaluation require CUDA. The bootstrap script can run on CPU.

Obtain [AISHELL-1](https://www.openslr.org/33/), [Common Voice 26.0 zh-CN](https://commonvoice.mozilla.org/fr/datasets), [AliMeeting](https://www.openslr.org/119/), [WenetSpeech](https://wenet-e2e.github.io/WenetSpeech/), [FLEURS](https://huggingface.co/datasets/google/fleurs), and the CC0 noise subset of the [DNS Challenge](https://github.com/microsoft/DNS-Challenge) from their providers under the respective terms. Use [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) as the base.

Run the preparation scripts with `--help` for local paths and input formats. Generated manifests must point to audio readable on your own machine. Stage 1 uses 60,000 AISHELL-1 and 29,699 Common Voice training entries. The archived AISHELL preparation helper consumes an upstream mixed manifest, and the AliMeeting preparation helper consumes a selection JSON. Official releases provide the source corpora. Ordered selections for the recovered Stage 1 and Stage 2 inputs are listed under `artifacts/selections/`. The recovered A1-E and A1-T training selections and reconstructed meeting groups are included. The results CSVs are transcriptions of the reported aggregate results.

## Training and evaluation

From the repository root, after placing the prepared manifests at the paths in `configs/` (or setting the overrides in each launcher):

```bash
bash scripts/run_h2a.sh
bash scripts/run_h3a_full.sh
bash scripts/run_h3a_noali.sh
```

Set `H2_ADAPTER` to the adapter at Stage 1 update 4,000 when running the two Stage 2 launchers. The launchers read arguments directly. The files under `configs/` document settings for reference. Consult Table A.1 for the evaluated checkpoints. Keep the w/o Target update-800 checkpoint for the fixed-update contrast, separately from the representative update-600 checkpoint. Stage 2 candidate mixtures (AISHELL-1 / Common Voice / AliMeeting) are 21,000 / 24,000 / 15,000 for Full, 30,301 / 29,699 / 0 for w/o Target, and 27,000 / 27,000 / 6,000 for the 10% replay comparison. The A1-E cap is 4,800 and its reported checkpoint is 2,000. A1-T has a cap of 6,607 with the selected checkpoints recorded in Table A.1. Use `python -m reproduction.training.train_single_stage --help` and the paper settings for single-stage runs. The Standard LoRA settings verified from the original run are given below.

Set `ADAPTER`, `MODEL_TAG`, `AISHELL_WAV_ROOT`, `AISHELL_TRANSCRIPT`, `CV_TEST_MANIFEST`, `WENET_NET_MANIFEST`, and `WENET_MEETING_MANIFEST` to local values, then run `bash scripts/eval_public.sh`.

## Additional baseline and multilingual evaluation

For Standard LoRA (Table 7), use the same Stage 1 and Full Stage 2 manifests as the progressive recipe. Set seed 20260911, an effective batch size of 16, rank 32, alpha 16, dropout 0.05, and 5% warmup. Set `--no-rslora` on the Stage 1 entry point. Train for one epoch with learning rate 5e-5 and evaluate every 1,000 updates. The original run ended at 5,607 and selected update 5,000 by development corpus CER. Pass the exported adapter to `reproduction.training.train_lora_h3` with `--max-steps 1000 --eval-steps 100 --lr 1e-5 --seed 20260911`. Stage 2 selected update 500 by development macro corpus CER. Its exported adapter uses the original conventional LoRA scaling.

For Table 9, prepare separate manifests containing the first 300 test utterances for `en_us`, `ja_jp`, and `de_de`. Run each command for Whisper-Turbo, then repeat with `--adapter /path/to/full-update-800` and a different output filename.

```bash
python -m reproduction.evaluation.eval_fleurs_english --manifest /path/en_us.jsonl --limit 300 --out data/paper_eval/fleurs_en.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config ja_jp --manifest /path/ja_jp.jsonl --out data/paper_eval/fleurs_ja.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config de_de --manifest /path/de_de.jsonl --out data/paper_eval/fleurs_de.jsonl
```

English WER uses Whisper's EnglishTextNormalizer. German WER and Japanese CER use BasicTextNormalizer, with whitespace removed for Japanese CER.

## Local input and output formats

| Input or output | Format |
| --- | --- |
| Audio manifest | JSON Lines with an utterance `id`, local audio path (`wav`), and reference `text`. Keep manifests local. |
| Evaluation predictions | JSON Lines with the utterance `id`, reference text, and prediction `hyp`. The public evaluation launcher writes files under `data/paper_eval/`. |
| Meeting map for bootstrap | CSV with header `id,meeting_id` and one row for every evaluated utterance. |
| Reported results | UTF-8 CSV files copied from the manuscript tables. Differences in `meeting_comparisons.csv` are signed percentage points, system A minus system B. |

## Meeting-level inference

Recompute the three paper comparisons directly from the released edit counts using the [deterministic CPU commands and comparison table](artifacts/README.md#deterministic-recomputation-of-the-three-paper-comparisons). The prediction-based interface below also supports new runs.

The companion implementation uses normalized character edit counts, resamples meetings as clusters, and applies the same draws to each fitted seed pair. Use `--pair` once for a single model pair or once per seed pair for the pooled comparison. Supply a CSV covering exactly the evaluated IDs with columns `id,meeting_id`. Group by actual meetings from the original metadata, including recording date, venue and session, rather than treating each utterance or audio segment as an independent meeting.

```bash
python -m reproduction.analysis.meeting_cluster_bootstrap \
  --pair /path/system_a.jsonl /path/system_b.jsonl \
  --mapping /path/meeting_ids.csv --seed 42 --replicates 20000
```

The seed shown is an example. The mapping reconstructed from official metadata is in `artifacts/meeting_groups.csv`. The original bootstrap random seed remains unverified. The expected paper subset has 8,370 utterances, 197 meetings, and 220,385 normalized reference characters. The reported intervals condition on the fitted models.

`reproduction/evaluation/whisper_basic_norm.py` adapts the Whisper normalizer by OpenAI under the [upstream MIT license](https://github.com/openai/whisper/blob/main/LICENSE). Third-party corpora retain their own terms.


## Adapter checkpoints

Load each adapter separately with PEFT over [Whisper large-v3-turbo, revision 41f01f3](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). For the representative meeting adaptation model, use Full, seed 20260911, Stage 2 update 800. Validate it on the intended workload before replacing an existing production model.

Each archive contains the adapter weights and configuration plus SHA256SUMS. Extract it into a separate directory and run `shasum -a 256 -c SHA256SUMS` there. Seed suffixes denote 20260911, 20260921, and 20260931. Full, no-target, and target-only updates refer to Stage 2. Single-stage updates are cumulative.

| Run | Update | Archive |
| --- | ---: | --- |
| full-s11 | 800 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s11-step800.tar) |
| full-s21 | 1000 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s21-step1000.tar) |
| full-s31 | 800 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s31-step800.tar) |
| no-target-s11 | 600 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s11-step600.tar) |
| no-target-s11-fixed | 800 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s11-fixed-step800.tar) |
| no-target-s21 | 200 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s21-step200.tar) |
| no-target-s31 | 600 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s31-step600.tar) |
| target-only | 800 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/target-only-step800.tar) |
| a1e-s11 | 2000 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1e-s11-step2000.tar) |
| a1t-s11 | 4800 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s11-step4800.tar) |
| a1t-s21 | 5200 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s21-step5200.tar) |
| a1t-s31 | 5600 | [Download](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s31-step5600.tar) |
