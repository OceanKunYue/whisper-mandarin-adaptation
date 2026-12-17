#!/usr/bin/env python3
"""用第一刀 LoRA 适配器在 AISHELL-1 test 上打 CER（口径与基线脚本相同）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
CLOUD_HF_CACHE = Path("data/hf-cache")


def prepare_hf_env() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
    if CLOUD_HF_CACHE.is_dir():
        os.environ.setdefault("HF_HOME", str(CLOUD_HF_CACHE))


def resolve_base(repo_id: str) -> str:
    if repo_id == "openai/whisper-large-v3":
        override = (os.environ.get("WHISPER_LARGE_V3") or "").strip()
        if override and Path(override, "model.safetensors").is_file():
            return override
        snaps = CLOUD_HF_CACHE / "hub" / "models--openai--whisper-large-v3" / "snapshots"
        if snaps.is_dir():
            hits = [p for p in snaps.iterdir() if (p / "model.safetensors").is_file()]
            if hits:
                return str(hits[0])
    return repo_id


from reproduction.evaluation.asr_official_eval import PROTOCOL as NORM_PROTOCOL
from reproduction.evaluation.asr_official_eval import norm, sentence_cer as cer


def load_transcript(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            uid, chars = parts[0], parts[1:]
            out[uid] = "".join(chars)
    return out


def find_wavs(wav_root: Path) -> dict[str, Path]:
    return {p.stem: p for p in wav_root.rglob("*.wav")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--adapter",
        default="exp/lora_knife1/adapter",
        help="LoRA 目录；官方基线传空字符串",
    )
    ap.add_argument("--base", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--wav-root", default="data/aishell-1/data_aishell/wav/test")
    ap.add_argument(
        "--transcript",
        default="data/aishell-1/data_aishell/transcript/aishell_transcript_v0.8.txt",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--from-jsonl",
        default="",
        help="评测该 jsonl 的 wav（id + wav + text_gold/text），用于与 Qwen 老师同子集对比",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--no-repeat-ngram-size",
        type=int,
        default=0,
        help="HF constrained decoding; 0 preserves the frozen greedy baseline",
    )
    ap.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="HF token repetition penalty; 1.0 preserves the frozen greedy baseline",
    )
    args = ap.parse_args()

    if args.no_repeat_ngram_size < 0:
        raise SystemExit("--no-repeat-ngram-size must be >= 0")
    if args.repetition_penalty < 1.0:
        raise SystemExit("--repetition-penalty must be >= 1.0")

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    prepare_hf_env()
    args.base = resolve_base(args.base)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = (args.adapter or "").strip()
    load_from = adapter if adapter else args.base
    local_only = Path(args.base).is_dir() and not adapter
    processor = WhisperProcessor.from_pretrained(
        load_from, language="zh", task="transcribe", local_files_only=local_only
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        args.base, torch_dtype=torch.float16, local_files_only=local_only
    )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device)
    model.eval()
    model.generation_config.language = "zh"
    model.generation_config.task = "transcribe"

    jobs: list[tuple[str, Path, str]] = []
    from_jsonl = (args.from_jsonl or "").strip()
    if from_jsonl:
        for line in Path(from_jsonl).open(encoding="utf-8"):
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = str(rec.get("id") or "")
            wav = Path(rec["wav"])
            gold = rec.get("text_gold") or rec.get("text") or ""
            if not uid or not wav.is_file():
                continue
            jobs.append((uid, wav, gold))
        if args.limit:
            jobs = jobs[: args.limit]
        if not jobs:
            raise SystemExit(f"no usable rows in {from_jsonl}")
    else:
        texts = load_transcript(Path(args.transcript))
        wavs = find_wavs(Path(args.wav_root))
        ids = sorted(set(texts) & set(wavs))
        if args.limit:
            ids = ids[: args.limit]
        if not ids:
            raise SystemExit("no overlapping utt ids")
        jobs = [(uid, wavs[uid], texts[uid]) for uid in ids]
    print(
        f"device={device} n={len(jobs)} base={args.base} adapter={adapter or None} "
        f"from_jsonl={from_jsonl or None} "
        f"no_repeat_ngram_size={args.no_repeat_ngram_size} "
        f"repetition_penalty={args.repetition_penalty}",
        flush=True,
    )

    rows = []
    for i, (uid, wav_path, gold) in enumerate(jobs, 1):
        audio = processor.feature_extractor(
            _load_16k(wav_path),
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.to(device, dtype=torch.float16)
        generate_kwargs = {
            "language": "zh",
            "task": "transcribe",
            "max_new_tokens": 128,
        }
        if args.no_repeat_ngram_size:
            generate_kwargs["no_repeat_ngram_size"] = args.no_repeat_ngram_size
        if args.repetition_penalty != 1.0:
            generate_kwargs["repetition_penalty"] = args.repetition_penalty
        with torch.no_grad():
            ids_out = model.generate(audio, **generate_kwargs)
        hyp = processor.batch_decode(ids_out, skip_special_tokens=True)[0].strip()
        c = cer(gold, hyp)
        rec = {
            "id": uid,
            "wav": str(wav_path),
            "text": gold,
            "hyp": hyp,
            "cer": round(c, 4),
            "ok": norm(gold) == norm(hyp),
        }
        rows.append(rec)
        print(
            f"progress {i}/{len(jobs)} CER={rec['cer']:.3f} ok={rec['ok']} gold={gold} hyp={hyp}",
            flush=True,
        )

    if args.out:
        out = Path(args.out)
    elif adapter:
        out = ROOT / "data" / "eval_aishell_test_lora_knife1.jsonl"
    else:
        out = ROOT / "data" / "eval_aishell_test_vanilla_large_v3.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in rows:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = len(rows)
    mean = sum(r["cer"] for r in rows) / n
    exact = sum(1 for r in rows if r["ok"]) / n
    N = sum(len(norm(r["text"])) for r in rows)

    def edits(ref: str, hyp: str) -> int:
        rr, hh = list(norm(ref)), list(norm(hyp))
        if not rr:
            return 0 if not hh else len(hh)
        dp = list(range(len(hh) + 1))
        for ii, rc in enumerate(rr, 1):
            prev = dp[0]
            dp[0] = ii
            for jj, hc in enumerate(hh, 1):
                cur = dp[jj]
                dp[jj] = prev if rc == hc else 1 + min(prev, dp[jj], dp[jj - 1])
                prev = cur
        return dp[-1]

    E = sum(edits(r["text"], r["hyp"]) for r in rows)
    summary = {
        "n": n,
        "mean_cer": round(mean, 4),
        "corpus_cer": round(E / N, 4) if N else 0,
        "exact": round(exact, 4),
        "norm_protocol": NORM_PROTOCOL,
        "adapter": adapter or None,
        "base": args.base,
        "decode": {
            "strategy": (
                "constrained_greedy"
                if args.no_repeat_ngram_size or args.repetition_penalty != 1.0
                else "greedy"
            ),
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "repetition_penalty": args.repetition_penalty,
            "max_new_tokens": 128,
        },
        "out": str(out),
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tag = f"LoRA {adapter}" if adapter else f"vanilla {args.base}"
    print(f"\n=== AISHELL-1 test {tag} ===", flush=True)
    print(
        f"n={n} mean_cer={mean:.4f} corpus_cer={E / N:.4f} exact={exact:.4f}",
        flush=True,
    )
    print(f"wrote {out}", flush=True)


def _load_16k(path: Path):
    import whisper

    return whisper.load_audio(str(path))


if __name__ == "__main__":
    main()
