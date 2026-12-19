<p align="center">
  <img src="assets/whisper-mandarin.png" width="100%" alt="OceanKunYue · Whisper Mandarin · Progressive rsLoRA for meeting speech">
</p>

<p align="center">
  <a href="./README.md">English</a>　·　<a href="./README.zh-CN.md">简体中文</a>
</p>
<p align="center">
  <a href="requirements.txt"><img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-235da6?style=flat-square"></a>
  <a href="https://huggingface.co/openai/whisper-large-v3-turbo"><img alt="Whisper large-v3-turbo" src="https://img.shields.io/badge/Whisper-large--v3--turbo-007e9e?style=flat-square"></a>
  <a href="reproduction/training/"><img alt="PEFT rsLoRA" src="https://img.shields.io/badge/PEFT-rsLoRA-235da6?style=flat-square"></a>
  <a href="https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/tag/paper-adapters-v1"><img alt="12 adapters" src="https://img.shields.io/badge/Adapters-12-007e9e?style=flat-square"></a>
</p>

# Whisper for Mandarin meetings

How much does meeting audio help when the training budget stays fixed? At Stage 2 update 800, replacing a quarter of the general Mandarin mixture with AliMeeting reduced WenetSpeech Meeting character error rate (CER) from **18.60% to 12.93%**.

This repository accompanies *Progressive Low-Rank Adaptation of Whisper for Mandarin Meeting Speech: Recognition and Representation Analysis*.

[**Download Full · step 800**](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s11-step800.tar)　·　[Verify on CPU](#verify)　·　[Train](#train)　·　[All adapters](#adapters)　·　[Result tables](results/)

## Which adapter should I try?

Start with **Full** for mixed workloads. It had the lowest four-test mean among the four systems in [Table 2](results/table_02.csv). If you only transcribe meetings, also test **Target-only**. It scored 0.62 percentage points better on Meeting, with higher error rates on the other three tests.

| CER ↓ | AISHELL-1 | Common Voice zh-CN | WenetSpeech Net | WenetSpeech Meeting | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base-CN | 4.12% | 10.74% | 11.97% | 17.71% | 11.14% |
| w/o Target | **4.11%** | **10.40%** | 12.14% | 18.33% | 11.25% |
| Target-only | 4.55% | 11.09% | 11.30% | **12.31%** | 9.81% |
| Full | 4.13% | 10.70% | **11.04%** | 12.93% | **9.70%** |

> Why two scores for w/o Target? Table 2 uses its selected checkpoint at step 600 (18.33%). The [fixed-step comparison](results/meeting_comparisons.csv) uses step 800 for both models. Full minus w/o Target is **−5.67 percentage points** (95% meeting-cluster CI [−6.29, −5.08]).

Does progressive training always win? Across [three seed pairs](results/table_06.csv), single-stage A1-T averaged 0.43 points lower Meeting CER than Full. The direction reversed for one pair. See [per-test means](results/table_05.csv) and [individual runs](results/table_a2.csv).

<a id="verify"></a>
## Verify the results on CPU

Use Python 3.12. The first check needs only the standard library. It verifies six checkpoint selections and the three-seed summaries without downloading audio or weights.

```bash
git clone https://github.com/OceanKunYue/whisper-mandarin-adaptation.git
cd whisper-mandarin-adaptation
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/check_release.py
```

To reproduce the [six-decimal CSV](results/meeting_comparisons_recomputed.csv), use the recorded NumPy version in this isolated environment. Use a separate environment for training.

```bash
python -m pip install numpy==2.3.5
python -m reproduction.analysis.recompute_meeting_comparisons --seed 42 --replicates 20000 > recomputed.csv
diff -u results/meeting_comparisons_recomputed.csv recomputed.csv
```

Each draw samples 197 meetings with replacement. All pairs share the draws across 8,370 utterances and 220,385 normalized reference characters. Seed 42 reproduces the released recomputation. The original draw order and seed remain unknown. See [artifact provenance](artifacts/README.md).

## How the model learns

1. **General Mandarin** · Train a rank-stabilized LoRA adapter on 60,000 AISHELL-1 and 29,699 Common Voice samples.
2. **Meeting adaptation** · Continue from Stage 1 update 4,000. Each candidate pool below contains 60,000 entries. Compare models at matched steps or use the [selected checkpoints](results/table_a1.csv).

| Stage 2 | AISHELL-1 | Common Voice | AliMeeting |
| --- | ---: | ---: | ---: |
| Full | 21,000 | 24,000 | 15,000 |
| w/o Target | 30,301 | 29,699 | 0 |
| 10% AliMeeting | 27,000 | 27,000 | 6,000 |

## Tools and dependencies

| Task | Tools |
| --- | --- |
| Training and decoding | Python 3.12 · PyTorch 2.5.1 (paper) · CUDA · Transformers 4.57.6 · Accelerate 1.12.0 |
| Adapters and weights | PEFT 0.20.0 · rsLoRA · LoRA · Safetensors |
| Data and audio | Hugging Face Datasets · ijson · FFmpeg · pydub |
| Scoring and analysis | openai-whisper · NumPy · CER / WER · meeting-cluster bootstrap · linear CKA |

<a id="train"></a>
## Train and evaluate

Install FFmpeg. From the repository root, create a fresh environment and install a CUDA-compatible PyTorch build before installing [dependencies](requirements.txt).

```bash
python3.12 -m venv .train
source .train/bin/activate
# Install PyTorch for your CUDA version here.
python -m pip install -r requirements.txt
```

Obtain the corpora under their respective terms · [AISHELL-1](https://www.openslr.org/33/), [Common Voice 26.0 zh-CN](https://commonvoice.mozilla.org/fr/datasets), [AliMeeting](https://www.openslr.org/119/), [WenetSpeech](https://wenet-e2e.github.io/WenetSpeech/), [FLEURS](https://huggingface.co/datasets/google/fleurs) · CC0 · [DNS Challenge](https://github.com/microsoft/DNS-Challenge)

Use [preparation scripts](reproduction/data_prep/) with `--help`. The AISHELL helper expects an upstream mixed manifest and the AliMeeting helper expects a selection JSON. [Ordered IDs](artifacts/selections/) identify the samples. Supply local audio paths in JSONL, one record per line.

```json
{"id":"meeting-001-0001","wav":"/data/meeting-001-0001.wav","text":"我们开始今天的会议"}
```

Check paths in the [launchers](scripts/). They read environment variables and command arguments directly. [Configs](configs/) document the settings. Replace the example path with the exported Stage 1 adapter.

```bash
bash scripts/run_h2a.sh
export H2_ADAPTER=/path/to/stage1-step4000/adapter
bash scripts/run_h3a_full.sh
bash scripts/run_h3a_noali.sh
```

For public evaluation, set the following paths. Predictions are written to `data/paper_eval/`.

```bash
export ADAPTER=/path/to/full-step800/adapter MODEL_TAG=full-s11
export AISHELL_WAV_ROOT=/data/aishell/wav AISHELL_TRANSCRIPT=/data/aishell/transcript.txt
export CV_TEST_MANIFEST=/data/cv-test.jsonl
export WENET_NET_MANIFEST=/data/net.jsonl
export WENET_MEETING_MANIFEST=/data/meeting.jsonl
bash scripts/eval_public.sh
```

<details>
<summary><b>Single-stage and standard LoRA baselines</b></summary>

A1-E cap is 4,800 and its reported checkpoint is 2,000. A1-T has a cap of 6,607 with the selected checkpoints recorded in Table A.1. Use `python -m reproduction.training.train_single_stage --help` and the paper settings for single-stage runs.

For Standard LoRA (Table 7), use the same Stage 1 and Full Stage 2 manifests as the progressive recipe. Set seed 20260911, an effective batch size of 16, rank 32, alpha 16, dropout 0.05, and 5% warmup. Set `--no-rslora` on the Stage 1 entry point. Train for one epoch with learning rate 5e-5 and evaluate every 1,000 updates. The original run ended at 5,607 and selected update 5,000 by development corpus CER. Pass the exported adapter to `reproduction.training.train_lora_h3` with `--max-steps 1000 --eval-steps 100 --lr 1e-5 --seed 20260911`. Stage 2 selected update 500 by development macro corpus CER. Its exported adapter uses the original conventional LoRA scaling.

</details>

<details>
<summary><b>FLEURS · English, Japanese and German</b></summary>

For Table 9, prepare separate manifests containing the first 300 test utterances for `en_us`, `ja_jp`, and `de_de`. Run each command for Whisper-Turbo, then repeat with `--adapter /path/to/full-update-800` and a different output filename.

```bash
python -m reproduction.evaluation.eval_fleurs_english --manifest /path/en_us.jsonl --limit 300 --out data/paper_eval/fleurs_en.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config ja_jp --manifest /path/ja_jp.jsonl --out data/paper_eval/fleurs_ja.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config de_de --manifest /path/de_de.jsonl --out data/paper_eval/fleurs_de.jsonl
```

English WER uses Whisper's EnglishTextNormalizer. German WER and Japanese CER use BasicTextNormalizer, with whitespace removed for Japanese CER.

</details>

<details>
<summary><b>Compare your own predictions</b></summary>

Align JSONL predictions by `id` with reference `text` and hypothesis `hyp`. Supply an `id,meeting_id` CSV covering exactly those IDs. Group by date, venue and session. Repeat `--pair` for each fitted seed pair. Intervals condition on the fitted models.

```bash
python -m reproduction.analysis.meeting_cluster_bootstrap \
  --pair /path/system_a.jsonl /path/system_b.jsonl \
  --mapping /path/meeting_ids.csv --seed 42 --replicates 20000
```

</details>

## Explore the experiments

- [Noise and robustness](results/table_08.csv) · [FLEURS](results/table_09.csv) · [Evaluation scripts](reproduction/evaluation/)
- [LoRA subspaces](reproduction/analysis/analyze_lora_subspaces.py) · [Activation similarity](reproduction/analysis/analyze_activation_cka.py) · [Linear CKA](results/table_13.csv)
- [Sample IDs and edit counts](artifacts/README.md) · [Release inventory](FILES.txt)

<a id="adapters"></a>
## Adapter checkpoints

Load one adapter at a time with PEFT on [Whisper large-v3-turbo · 41f01f3](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). Extract each archive separately and run the following command next to its checksum file. Validate on your own recordings before deployment.

```bash
shasum -a 256 -c SHA256SUMS
```

<details>
<summary><b>All 12 adapters · paper-adapters-v1</b></summary>

Seed suffixes denote 20260911, 20260921 and 20260931. Single-stage steps are cumulative. Other steps refer to Stage 2.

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

</details>

The [normalizer](reproduction/evaluation/whisper_basic_norm.py) adapts OpenAI Whisper code under the [upstream MIT license](https://github.com/openai/whisper/blob/main/LICENSE). Third-party datasets retain their own terms.

## External Mandarin benchmark

![Mandarin CER on the Open ASR Leaderboard test sets](benchmarks/open_asr_v1.16.1/mandarin_cer.png)

Full is the Stage 2 update-800 adapter (seed 20260911). We matched saved
hypotheses to all 7,176 AISHELL-1 and 945 FLEURS Mandarin items by utterance ID.
We scored the matched hypotheses against the benchmark references using the
benchmark Mandarin normalizer (code revision
`37ec1733e82b225635537b793dcd4b0c6463b870`). The Mandarin test files were from
dataset revision `fe1a37252229ee76ae742d62657bd13be1671ad3`. The two-test mean
weights both tests equally.

Full is our evaluation. Reference model results are from the
[Open ASR Leaderboard v1.16.1](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard?version=1.16.1)
and reflect separately executed inference configurations. The figure shows
four selected reference models. The [full comparison table](benchmarks/open_asr_v1.16.1/mandarin_comparison.csv)
and [rescore counts](benchmarks/open_asr_v1.16.1/mandarin_official_reference_rescore.csv)
record the numeric results.

To regenerate the figure, run
`python benchmarks/open_asr_v1.16.1/plot_mandarin.py benchmarks/open_asr_v1.16.1`.
To rescore saved hypotheses, put the pinned Open ASR evaluation repository on
`PYTHONPATH`, install PyArrow, regex, RapidFuzz, OpenCC and WeText, then run
`python benchmarks/open_asr_v1.16.1/rescore_mandarin.py DATASET TEST_PARQUET PREDICTIONS_JSONL`.
The prediction input has `id` and `hyp` fields, with an optional `text` field for
checking the historical references.

## AISHELL-1 leaderboard and deployment trade-offs

![AISHELL-1 character error rates with Full highlighted](benchmarks/aishell1/01_aishell1_ranking.png)

[Vector PDF](benchmarks/aishell1/01_aishell1_ranking.pdf) ·
[Ranking data](benchmarks/aishell1/aishell1_only.csv) ·
[Download the three interactive charts](https://raw.githubusercontent.com/OceanKunYue/whisper-mandarin-adaptation/main/benchmarks/aishell1/interactive.html)

Open the downloaded HTML in a browser to hover over model points, zoom, and export plots. It contains CER versus inference speed, checkpoint size, and parameter count. Competitor CER values come from the [Open ASR Leaderboard v1.16.1](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard?version=1.16.1). Full's **4.12% AISHELL-1 CER** is a local evaluation using the benchmark references and Mandarin normalization. The published Turbo score of **6.15%** serves as external context.

In our shared paper evaluation, Full reduced CER from **9.21% to 4.13%** on AISHELL-1 and from **20.46% to 12.93%** on WenetSpeech Meeting relative to the original Turbo. The update-800 adapter adds **111.5 MB** and **27.85 million parameters** to the same frozen base. The original multilingual base remains available as a separate deployment option.

On the same RTX 4090, with batch size 8 and all 7,176 AISHELL-1 utterances, Turbo achieved **143.77 RTFx** and Turbo with the unmerged Full adapter achieved **75.69 RTFx**. This is **47.35% lower generation throughput** for Full. Timing covers the generation stage, including input transfer to the GPU, with warm-up excluded. Other speed points use leaderboard metadata and may reflect different hardware and timing conventions. The dashed frontier uses leaderboard entries. [Paired timing data](benchmarks/aishell1/paired_aishell_speed.json)

### Interactive trade-off charts

Click a preview to open the interactive chart.

**CER vs inference speed**

[![CER vs inference speed](benchmarks/aishell1/aishell1_pareto_speed.png)](https://oceankunyue.github.io/whisper-mandarin-adaptation/02_cer_vs_speed.html)

**CER vs checkpoint size**

[![CER vs checkpoint size](benchmarks/aishell1/aishell1_pareto_size.png)](https://oceankunyue.github.io/whisper-mandarin-adaptation/03_cer_vs_size.html)

**CER vs parameter count**

[![CER vs parameter count](benchmarks/aishell1/aishell1_pareto_params.png)](https://oceankunyue.github.io/whisper-mandarin-adaptation/04_cer_vs_parameters.html)
