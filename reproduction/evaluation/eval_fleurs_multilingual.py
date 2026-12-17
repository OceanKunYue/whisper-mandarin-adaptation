#!/usr/bin/env python3
"""Evaluate Whisper Turbo/LoRA on FLEURS Japanese CER or German WER."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from whisper.normalizers import BasicTextNormalizer

LANGUAGE = {
    "ja_jp": {"decode": "ja", "metric": "cer"},
    "de_de": {"decode": "de", "metric": "wer"},
}


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    dp = list(range(len(hyp) + 1))
    for i, ref_item in enumerate(ref, 1):
        previous = dp[0]
        dp[0] = i
        for j, hyp_item in enumerate(hyp, 1):
            current = dp[j]
            dp[j] = previous if ref_item == hyp_item else 1 + min(previous, dp[j], dp[j - 1])
            previous = current
    return dp[-1]


def normalize(text: str, metric: str, normalizer: BasicTextNormalizer) -> str:
    text = normalizer(text).strip()
    return re.sub(r"\s+", "", text) if metric == "cer" else " ".join(text.split())


def units(text: str, metric: str) -> list[str]:
    return list(text) if metric == "cer" else text.split()


def load_previous(path: Path) -> tuple[list[dict], set[str]]:
    if not path.is_file():
        return [], set()
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows, {str(row.get("id") or "") for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", choices=LANGUAGE, required=True)
    parser.add_argument("--base", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    spec = LANGUAGE[args.config]
    jobs = [json.loads(line) for line in Path(args.manifest).open(encoding="utf-8") if line.strip()]
    if any(row.get("config") != args.config for row in jobs):
        raise SystemExit("manifest config does not match --config")

    processor = WhisperProcessor.from_pretrained(args.base, language=spec["decode"], task="transcribe")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(args.base, dtype=dtype)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.to(device).eval()

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    results, done = load_previous(output) if args.resume else ([], set())
    if output.exists() and not args.resume:
        output.unlink()
    normalizer = BasicTextNormalizer()
    import whisper

    for index, row in enumerate(jobs, 1):
        if str(row.get("id") or "") in done:
            continue
        batch = processor.feature_extractor(
            whisper.load_audio(row["wav"]), sampling_rate=16000,
            return_tensors="pt", return_attention_mask=True,
        )
        features = batch.input_features.to(device, dtype=next(model.parameters()).dtype)
        attention_mask = batch.attention_mask.to(device)
        with torch.no_grad():
            generated = model.generate(
                features, attention_mask=attention_mask,
                language=spec["decode"], task="transcribe", max_new_tokens=128,
            )
        hyp_raw = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        ref_norm = normalize(str(row["text_gold"]), spec["metric"], normalizer)
        hyp_norm = normalize(hyp_raw, spec["metric"], normalizer)
        ref_units, hyp_units = units(ref_norm, spec["metric"]), units(hyp_norm, spec["metric"])
        errors = edit_distance(ref_units, hyp_units)
        result = {
            **row, "hyp_raw": hyp_raw, "ref_norm": ref_norm, "hyp_norm": hyp_norm,
            "errors": errors, "ref_units": len(ref_units),
            spec["metric"]: errors / max(1, len(ref_units)),
        }
        results.append(result)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"[{index}/{len(jobs)}] {spec['metric']}={result[spec['metric']]:.3f} hyp={hyp_raw[:60]!r}", flush=True)

    total_errors = sum(int(row["errors"]) for row in results)
    total_units = sum(int(row["ref_units"]) for row in results)
    summary = {
        "n": len(results),
        f"corpus_{spec['metric']}": total_errors / max(1, total_units),
        "exact": sum(row["ref_norm"] == row["hyp_norm"] for row in results) / max(1, len(results)),
        "normalizer": "Whisper BasicTextNormalizer",
        "config": args.config,
        "decode_language": spec["decode"],
        "metric": spec["metric"],
        "base": args.base,
        "adapter": args.adapter or None,
        "manifest": args.manifest,
        "device": device,
        "out": str(output),
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
