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

# 用 Whisper 识别普通话会议语音

训练步数相同，加入会议语音能带来多少提升？第二阶段同样训练到第 800 步，使用含 25% AliMeeting 的混合数据，相比纯通用语料继续训练，WenetSpeech Meeting 上的字错误率（CER）从 **18.60% 降至 12.93%**。

本仓库提供以下研究的代码、适配器和实验记录 *Progressive Low-Rank Adaptation of Whisper for Mandarin Meeting Speech: Recognition and Representation Analysis*.

[**下载 Full · 第 800 步**](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s11-step800.tar)　·　[CPU 统计复核](#verify)　·　[训练](#train)　·　[全部适配器](#adapters)　·　[全部结果](results/)

## 从这里开始

| 目标 | 入口 | 所需资源 |
| --- | --- | --- |
| 试用会议识别模型 | [用自己的会议录音快速试用](#quickstart) | Whisper large-v3-turbo 底座和推理环境 |
| 核对论文的会议级统计 | [在 CPU 上重算](#verify) | Python 与仓库内的编辑次数和会议映射 |
| 从音频重新训练或评测 | [训练与评测](#train) | 语料访问权限、本地清单和 CUDA 环境 |

<a id="quickstart"></a>
## 用我们微调后的 Whisper 模型转写自己的会议录音

此示例使用 Whisper large-v3-turbo 底座和我们在第二阶段第 800 步保存的 Full 适配器。

在 Bash 或 Zsh 里，先确认 Git、Python 3.12（`python3.12`）、curl、tar 和 shasum 可用，并切换到想存放仓库的目录。仓库自带的 WAV 可以直接试跑。转写 MP3 或需要重采样的 WAV 时，请安装 FFmpeg（macOS 可用 `brew install ffmpeg`，Ubuntu 可用 `sudo apt install ffmpeg`）。

```bash
git clone https://github.com/OceanKunYue/whisper-mandarin-adaptation.git
cd whisper-mandarin-adaptation
python3.12 -m venv .inference
source .inference/bin/activate
python -m pip install torch transformers==4.57.6 peft==0.20.0 numpy soundfile
mkdir -p weights/full-step800
curl -fL https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s11-step800.tar -o weights/full-step800.tar
tar -xf weights/full-step800.tar -C weights/full-step800
(cd weights/full-step800 && shasum -a 256 -c SHA256SUMS)
python scripts/transcribe.py examples/mandarin_meeting.wav --adapter weights/full-step800 --output meeting-example.txt
```

上面的命令使用仓库自带的[双人合成普通话会议示例 WAV](examples/mandarin_meeting.wav)（[台词与实测输出](examples/README.md)），结果保存到 `meeting-example.txt`。转写自己的录音时，换成实际文件路径：

```bash
python scripts/transcribe.py "/path/to/meeting.mp3" --adapter weights/full-step800 --output meeting.txt
```

首次运行会下载固定版本的 Whisper 底座。脚本将长录音按 30 秒分段，打印文本并写入 UTF-8 文件。检测到 CUDA 时用 GPU，否则用 CPU。若底座已下载，传入 `--base /path/to/local-model`。

## 普通话评测

### 通用普通话与会议识别

![AISHELL-1 和 WenetSpeech Meeting 的字符错误率](benchmarks/mandarin_meeting_comparison/mandarin_meeting.png)

七个模型使用同一批 **7,176 条 AISHELL-1** 和 **8,370 条 WenetSpeech Meeting** 音频、相同的参考文本和 CER 计算规则。评分采用 Whisper BasicTextNormalizer，去除空白后计算整套语料的字符错误率。Full 是第二阶段第 800 步的适配器（种子 20260911）。与原始 Turbo 相比，Full 在 AISHELL-1 的 CER 从 **9.21% 降至 4.13%**，在 WenetSpeech Meeting 从 **20.46% 降至 12.93%**。对照中的若干中文专用模型取得了更低的 CER。

[矢量 PDF](benchmarks/mandarin_meeting_comparison/mandarin_meeting.pdf) · [分数与编辑次数](benchmarks/mandarin_meeting_comparison/cer.csv) · [Kimi-Audio 和 Hy ASR 公开成绩](benchmarks/mandarin_meeting_comparison/published_mandarin_scores.md)

### AISHELL-1 公开榜单快照

![AISHELL-1 字符错误率榜单，Full 已高亮](benchmarks/aishell1/01_aishell1_ranking.png)

[Open ASR Leaderboard v1.16.1](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard?version=1.16.1) 提供外部参照。使用榜单参考文本和中文归一化规则重算已有预测后，Full 的 CER 为 **4.12%**。上面的同口径双面板采用论文自己的评分流程。

[矢量 PDF](benchmarks/aishell1/01_aishell1_ranking.pdf) · [榜单数据](benchmarks/aishell1/aishell1_only.csv)

### 部署取舍

点击预览图可打开交互页面。三张图的横轴均为公开榜单对照中的 AISHELL-1 CER。

#### CER 与权重体积

Full 的部署权重约 **1.73 GB**，其中独立适配器约 **111.5 MB**。原始 Turbo 约 **1.62 GB**。这些数值表示权重文件占用的磁盘空间。

[![CER 与权重体积](benchmarks/aishell1/aishell1_pareto_size.png)](https://oceankunyue.github.io/whisper-mandarin-adaptation/03_cer_vs_size.html)

#### CER 与参数量

Full 约有 **8.37 亿**参数，其中适配器约 **2,785 万**，比冻结的 Turbo 底座增加约 **3.4%**。其他模型采用榜单公布的参数量。

[![CER 与参数量](benchmarks/aishell1/aishell1_pareto_params.png)](https://oceankunyue.github.io/whisper-mandarin-adaptation/04_cer_vs_parameters.html)

## 如何选择适配器？

兼顾通用语音和会议转写时，建议先试 **Full**。它在[表 2](results/table_02.csv) 四个系统中的四项平均 CER 最低。只做会议转写时，也值得试试 **Target-only**。它在会议集上低了 0.62 个百分点，但另外三项的错误率都更高。

| CER ↓ | AISHELL-1 | Common Voice zh-CN | WenetSpeech Net | WenetSpeech Meeting | 平均 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base-CN | 4.12% | 10.74% | 11.97% | 17.71% | 11.14% |
| w/o Target | **4.11%** | **10.40%** | 12.14% | 18.33% | 11.25% |
| Target-only | 4.55% | 11.09% | 11.30% | **12.31%** | 9.81% |
| Full | 4.13% | 10.70% | **11.04%** | 12.93% | **9.70%** |

> 为什么 w/o Target 有两个分数？表 2 用的是选中的第 600 步（18.33%）。[固定步数对照](results/meeting_comparisons.csv)统一使用第 800 步。Full 减去 w/o Target 为 **−5.67 个百分点**，按会议重采样的 95% 置信区间为 [−6.29, −5.08]。

渐进训练是否总占优？在[三组配对种子](results/table_06.csv)中，单阶段 A1-T 的会议 CER 相对 Full 的平均配对差值为 **−0.43 个百分点**，95% 置信区间为 **[−0.83, −0.03]**，以这三对已训练模型为条件，其中一组的差值方向相反。详见[分测试集均值](results/table_05.csv)和[各次运行结果](results/table_a2.csv)。

<a id="verify"></a>
## 在 CPU 上重算已报告的统计结果

使用 Python 3.12。第一项检查只依赖标准库，核对六个检查点及三个种子的汇总值，无需下载音频或模型。

```bash
git clone https://github.com/OceanKunYue/whisper-mandarin-adaptation.git
cd whisper-mandarin-adaptation
python3.12 -m venv .venv
source .venv/bin/activate
python scripts/check_release.py
```

若要复算[保留六位小数的 CSV](results/meeting_comparisons_recomputed.csv)，请在此独立环境中使用复算时记录的 NumPy 版本。训练另建环境。

```bash
python -m pip install numpy==2.3.5
python -m reproduction.analysis.recompute_meeting_comparisons --seed 42 --replicates 20000 > recomputed.csv
diff -u results/meeting_comparisons_recomputed.csv recomputed.csv
```

每轮有放回地抽取 197 场会议，所有模型对共用抽样结果。评测集含 8,370 条语音、220,385 个归一化参考字符。种子 42 对应公开的复算结果，原始抽样顺序和种子仍未确认。详见[实验记录说明](artifacts/README.md)。

## 训练方案

1. **通用普通话** · 用 60,000 条 AISHELL-1 和 29,699 条 Common Voice 样本训练秩稳定低秩适配器（rsLoRA）。
2. **会议适配** · 从第一阶段第 4,000 步继续训练。下列每个候选池均含 60,000 条样本，可固定步数比较，也可使用[各自选中的检查点](results/table_a1.csv)。

| Stage 2 | AISHELL-1 | Common Voice | AliMeeting |
| --- | ---: | ---: | ---: |
| Full | 21,000 | 24,000 | 15,000 |
| w/o Target | 30,301 | 29,699 | 0 |
| 10% AliMeeting | 27,000 | 27,000 | 6,000 |

## 技术栈与依赖

| 用途 | 库与工具 |
| --- | --- |
| 训练与解码 | Python 3.12 · PyTorch 2.5.1 (论文环境) · CUDA · Transformers 4.57.6 · Accelerate 1.12.0 |
| 适配器与权重 | PEFT 0.20.0 · rsLoRA · LoRA · Safetensors |
| 数据与音频 | Hugging Face Datasets · ijson · FFmpeg · pydub |
| 评分与分析 | openai-whisper · NumPy · CER / WER · 会议级 Bootstrap · linear CKA |

<a id="train"></a>
## 训练与评测

安装 FFmpeg，在仓库根目录创建新环境。先安装与本机 CUDA 匹配的 PyTorch，再安装[项目依赖](requirements.txt)。

```bash
python3.12 -m venv .train
source .train/bin/activate
# 在此安装匹配 CUDA 的 PyTorch。
python -m pip install -r requirements.txt
```

请按各自条款获取语料 · [AISHELL-1](https://www.openslr.org/33/), [Common Voice 26.0 zh-CN](https://commonvoice.mozilla.org/fr/datasets), [AliMeeting](https://www.openslr.org/119/), [WenetSpeech](https://wenet-e2e.github.io/WenetSpeech/), [FLEURS](https://huggingface.co/datasets/google/fleurs) · CC0 · [DNS Challenge](https://github.com/microsoft/DNS-Challenge)

运行[预处理脚本](reproduction/data_prep/)时可加 `--help` 查看参数。AISHELL 脚本需要上游混合清单，AliMeeting 脚本需要样本选择 JSON。按[有序样本 ID](artifacts/selections/) 对齐数据。音频清单使用 JSONL，每行一条，本地路径示例如下。

```json
{"id":"meeting-001-0001","wav":"/data/meeting-001-0001.wav","text":"我们开始今天的会议"}
```

请核对[启动脚本](scripts/)中的路径。脚本直接读取环境变量和命令行参数，[配置文件](configs/)供对照。将下方示例路径替换成第一阶段导出的适配器目录。

```bash
bash scripts/run_h2a.sh
export H2_ADAPTER=/path/to/stage1-step4000/adapter
bash scripts/run_h3a_full.sh
bash scripts/run_h3a_noali.sh
```

评测公开测试集时，请替换以下路径。预测结果写入 `data/paper_eval/`。

```bash
export ADAPTER=/path/to/full-step800/adapter MODEL_TAG=full-s11
export AISHELL_WAV_ROOT=/data/aishell/wav AISHELL_TRANSCRIPT=/data/aishell/transcript.txt
export CV_TEST_MANIFEST=/data/cv-test.jsonl
export WENET_NET_MANIFEST=/data/net.jsonl
export WENET_MEETING_MANIFEST=/data/meeting.jsonl
bash scripts/eval_public.sh
```

<details>
<summary><b>单阶段与标准 LoRA 基线</b></summary>

运行 `python -m reproduction.training.train_single_stage --help` 查看单阶段参数。A1-E 上限为 4,800 步，报告第 2,000 步。A1-T 上限为 6,607 步，各种子选择见[表 A.1](results/table_a1.csv)。

[表 7](results/table_07.csv) 的标准 LoRA 使用相同的第一阶段与 Full 第二阶段清单。种子 20260911，有效批大小 16，秩 32，alpha 16，dropout 0.05，预热比例 5%。

第一阶段加 `--no-rslora`，学习率 5e-5，训练一轮，每 1,000 步评测。共 5,607 步，按开发集语料级 CER 选第 5,000 步。将导出的适配器传给 `reproduction.training.train_lora_h3`，使用 `--max-steps 1000 --eval-steps 100 --lr 1e-5 --seed 20260911`。按开发集宏平均 CER 选第 500 步，保留标准 LoRA 缩放。

</details>

<details>
<summary><b>FLEURS · 英语、日语和德语</b></summary>

按[表 9](results/table_09.csv) 对每种语言取测试集前 300 条，分别制作清单。先运行基础模型，再添加 `--adapter /path/to/full-update-800` 并更换输出文件名重跑。英语 WER 使用 EnglishTextNormalizer，德语 WER 和日语 CER 使用 BasicTextNormalizer，日语额外去除空白。

```bash
python -m reproduction.evaluation.eval_fleurs_english --manifest /path/en_us.jsonl --limit 300 --out data/paper_eval/fleurs_en.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config ja_jp --manifest /path/ja_jp.jsonl --out data/paper_eval/fleurs_ja.jsonl
python -m reproduction.evaluation.eval_fleurs_multilingual --config de_de --manifest /path/de_de.jsonl --out data/paper_eval/fleurs_de.jsonl
```

</details>

<details>
<summary><b>比较自己的预测结果</b></summary>

预测 JSONL 包含 `id`、参考文本 `text` 和预测文本 `hyp`。另提供覆盖同一组 ID 的 `id,meeting_id` CSV，按日期、地点和场次还原真实会议。每对种子传一次 `--pair`。区间以已训练的模型为条件。

```bash
python -m reproduction.analysis.meeting_cluster_bootstrap \
  --pair /path/system_a.jsonl /path/system_b.jsonl \
  --mapping /path/meeting_ids.csv --seed 42 --replicates 20000
```

</details>

## 深入实验

- [噪声与鲁棒性](results/table_08.csv) · [FLEURS](results/table_09.csv) · [评测代码](reproduction/evaluation/)
- [LoRA 子空间](reproduction/analysis/analyze_lora_subspaces.py) · [激活相似度](reproduction/analysis/analyze_activation_cka.py) · [Linear CKA](results/table_13.csv)
- [样本 ID 与编辑计数](artifacts/README.md) · [原始发布清单](FILES.txt)

<a id="adapters"></a>
## 适配器下载

使用 PEFT，每次加载一个适配器。基础模型为 [Whisper large-v3-turbo · 41f01f3](https://huggingface.co/openai/whisper-large-v3-turbo/tree/41f01f3fe87f28c78e2fbf8b568835947dd65ed9). 每个归档单独解压，在校验文件所在目录执行以下命令。部署前请用自己的录音验证。

```bash
shasum -a 256 -c SHA256SUMS
```

<details>
<summary><b>全部 12 个适配器 · paper-adapters-v1</b></summary>

s11、s21、s31 分别对应 20260911、20260921、20260931。单阶段实验使用累计步数，其他实验使用第二阶段步数。

| 实验 | 步数 | 归档 |
| --- | ---: | --- |
| full-s11 | 800 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s11-step800.tar) |
| full-s21 | 1000 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s21-step1000.tar) |
| full-s31 | 800 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/full-s31-step800.tar) |
| no-target-s11 | 600 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s11-step600.tar) |
| no-target-s11-fixed | 800 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s11-fixed-step800.tar) |
| no-target-s21 | 200 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s21-step200.tar) |
| no-target-s31 | 600 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/no-target-s31-step600.tar) |
| target-only | 800 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/target-only-step800.tar) |
| a1e-s11 | 2000 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1e-s11-step2000.tar) |
| a1t-s11 | 4800 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s11-step4800.tar) |
| a1t-s21 | 5200 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s21-step5200.tar) |
| a1t-s31 | 5600 | [下载](https://github.com/OceanKunYue/whisper-mandarin-adaptation/releases/download/paper-adapters-v1/a1t-s31-step5600.tar) |

</details>
## 📜 许可协议

本项目采用 [PolyForm Noncommercial 1.0.0](LICENSE) 许可协议。

本项目旨在支持学术研究、教育及非商业用途。

除协议明确允许的情形外，未经 OceanKunYue 事先书面授权，
禁止将本项目用于商业用途。

如果您在学术研究中使用本项目，请引用我们的论文。

第三方组件保留其原始许可协议。

[文本归一化模块](reproduction/evaluation/whisper_basic_norm.py) 改编自 OpenAI Whisper，遵循[上游 MIT 许可](https://github.com/openai/whisper/blob/main/LICENSE)。第三方数据集遵循各自的使用条款。原始音频、参考转录和逐条解码文本不随仓库分发。可公开的样本 ID、会议分组和编辑次数见[复现资产说明](artifacts/README.md)。
