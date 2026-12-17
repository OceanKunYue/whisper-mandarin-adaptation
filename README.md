# Mandarin meeting adaptation with Whisper

Code and experiment artifacts for *Progressive Low-Rank Adaptation of Whisper for Mandarin Meeting Speech: Recognition and Representation Analysis*.

## What you can reproduce

- Inspect the reported aggregate results in [results/](results/) and run the CPU release check below.
- Rerun the training and evaluation workflows with locally prepared manifests and the appropriate model checkpoints.
- Recompute meeting-cluster intervals from aligned predictions and the original utterance-to-meeting mapping.

The package includes code, experiment settings, and aggregate tables. [Recovered artifacts](artifacts/README.md) include ordered sample IDs, adapter checksums, and fixed-update CER counts. The package also contains reconstructed meeting groups and single-stage edit counts. Exact reruns still depend on obtaining model weights and identifying the original bootstrap seed and draw order. [FILES.txt](FILES.txt) lists every tracked release file.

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
| Meeting-cluster paired inference | `reproduction.analysis.meeting_cluster_bootstrap` | `results/table_06.csv`, `results/meeting_comparisons.csv` |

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

Set `H2_ADAPTER` to the adapter at Stage 1 update 4,000 when running the two Stage 2 launchers. The launchers read arguments directly. The files under `configs/` document settings for reference. Consult Table A.1 for the evaluated checkpoints. Keep the w/o Target update-800 checkpoint for the fixed-update contrast, separately from the representative update-600 checkpoint. Stage 2 candidate mixtures (AISHELL-1 / Common Voice / AliMeeting) are 21,000 / 24,000 / 15,000 for Full, 30,301 / 29,699 / 0 for w/o Target, and 27,000 / 27,000 / 6,000 for the 10% replay comparison. The A1-E cap is 4,800 and its reported checkpoint is 2,000. A1-T has a cap of 6,607 with the selected checkpoints recorded in Table A.1. Use `python -m reproduction.training.train_single_stage --help` and the paper settings for single-stage runs. Some cloud-only assets and the final Standard LoRA launcher have not been recovered in this package.

Set `ADAPTER`, `MODEL_TAG`, `AISHELL_WAV_ROOT`, `AISHELL_TRANSCRIPT`, `CV_TEST_MANIFEST`, `WENET_NET_MANIFEST`, and `WENET_MEETING_MANIFEST` to local values, then run `bash scripts/eval_public.sh`.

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
