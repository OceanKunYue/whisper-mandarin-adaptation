#!/usr/bin/env python3
"""Scan Whisper's first-step <|nospeech|> probability without an external VAD.

This is a calibration/evaluation tool. It does not change model weights and it
must receive silence/noise directly, otherwise the measured probability is not
Whisper's own no-speech decision.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import whisper

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path, limit: int) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def rec_key(rec: dict) -> str:
    return str(rec.get("id") or rec.get("wav") or "")


def load_resume_rows(path: Path) -> list[dict]:
    """Keep complete JSON lines; drop a truncated last line after a kill/shutdown."""
    if not path.is_file():
        return []
    kept = []
    text = path.read_text(encoding="utf-8")
    if not text:
        return []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            kept.append(json.loads(line))
        except json.JSONDecodeError:
            break
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept),
        encoding="utf-8",
    )
    return kept


def resolve_wav(raw: str, project_root: str) -> Path:
    path = Path(raw)
    if path.is_file() or not project_root:
        return path
    parts = path.parts
    if "data" in parts:
        data_index = parts.index("data")
        candidate = Path(project_root).joinpath(*parts[data_index:])
        if candidate.is_file():
            return candidate
    return path


def compression_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    return len(raw) / len(zlib.compress(raw)) if raw else 0.0


def load_model(model_name: str, adapter: str, device: str):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor_source = adapter if adapter and (Path(adapter) / "preprocessor_config.json").is_file() else model_name
    processor = WhisperProcessor.from_pretrained(processor_source, language="zh", task="transcribe")
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = WhisperForConditionalGeneration.from_pretrained(model_name, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel

        base = PeftModel.from_pretrained(base, adapter)
    base.to(device)
    base.eval()
    base.generation_config.language = "zh"
    base.generation_config.task = "transcribe"
    return processor, base, dtype


def resolve_no_speech_id(tokenizer) -> int:
    unk = tokenizer.unk_token_id
    for tok in ("<|nospeech|>", "<|nocaptions|>"):
        token_id = tokenizer.convert_tokens_to_ids(tok)
        if token_id is not None and token_id >= 0 and token_id != unk:
            return int(token_id)
    raise SystemExit(
        f"tokenizer has no <|nospeech|> token (unk={unk}, "
        f"got {tokenizer.convert_tokens_to_ids('<|nospeech|>')})"
    )


def first_step_logits(model, input_features: torch.Tensor, start_id: int) -> torch.Tensor:
    # OpenAI Whisper records the no-speech probability at the SOT position,
    # before language/task/text tokens can affect the causal decoder state.
    decoder_input_ids = torch.tensor([[start_id]], device=input_features.device)
    return model(input_features=input_features, decoder_input_ids=decoder_input_ids).logits[:, 0, :]


def first_step_no_speech_prob(model, input_features: torch.Tensor, start_id: int, no_speech_id: int) -> float:
    logits = first_step_logits(model, input_features, start_id)
    return float(logits.float().softmax(dim=-1)[0, no_speech_id].item())


def generate_text(model, processor, input_features: torch.Tensor) -> tuple[str, float | None]:
    generated = model.generate(
        input_features,
        language="zh",
        task="transcribe",
        return_dict_in_generate=True,
        output_scores=True,
    )
    text = processor.batch_decode(generated.sequences, skip_special_tokens=True)[0].strip()
    avg_logprob = None
    if generated.scores:
        try:
            scores = model.compute_transition_scores(
                generated.sequences, generated.scores, normalize_logits=True
            )
            finite = scores[0][torch.isfinite(scores[0])]
            if finite.numel():
                avg_logprob = float(finite.mean().item())
        except (AttributeError, RuntimeError, ValueError):
            pass
    return text, avg_logprob


def summarize(rows: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = f"{row.get('kind', 'unknown')}|{row.get('bucket', 'unknown')}"
        grouped[key].append(row)
    groups = {}
    for key, items in sorted(grouped.items()):
        probs = np.asarray([x["no_speech_prob"] for x in items], dtype=np.float64)
        groups[key] = {
            "n": len(items),
            "p_nospeech_mean": float(probs.mean()),
            "p_nospeech_min": float(probs.min()),
            "p_nospeech_max": float(probs.max()),
            "p_nospeech_p50": float(np.quantile(probs, 0.5)),
            "p_nospeech_p90": float(np.quantile(probs, 0.9)),
            "nonempty_rate": round(sum(bool(x["hyp"]) for x in items) / len(items), 6),
        }
    return {"n": len(rows), "groups": groups}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--project-root",
        default="",
        help="remap a missing local .../data/... path under this cloud project root",
    )
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-generate", action="store_true", help="only scan P(<|nospeech|>)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="append to --out, skipping ids already written (use after a killed run)",
    )
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable; pass --device cpu for a slow local scan")
    rows = read_jsonl(Path(args.manifest), args.limit)
    processor, model, dtype = load_model(args.model, args.adapter, args.device)
    tokenizer = processor.tokenizer
    no_speech_id = resolve_no_speech_id(tokenizer)
    start_id = model.config.decoder_start_token_id
    print(
        f"start_id={start_id} no_speech_id={no_speech_id} "
        f"unk_id={tokenizer.unk_token_id} "
        f"no_speech_tok={tokenizer.convert_ids_to_tokens(no_speech_id)!r}",
        flush=True,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_rows = load_resume_rows(out_path) if args.resume else []
    done_keys = {rec_key(row) for row in done_rows if rec_key(row)}
    if args.resume:
        n_skip = sum(1 for rec in rows if rec_key(rec) in done_keys)
        print(f"resume {out_path}: kept={len(done_rows)} skip={n_skip} remain={len(rows) - n_skip}", flush=True)
    results = list(done_rows) if args.resume else []
    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as out:
        for i, rec in enumerate(rows, 1):
            if args.resume and rec_key(rec) in done_keys:
                continue
            wav = resolve_wav(rec["wav"], args.project_root)
            if not wav.is_file():
                print(f"SKIP missing {wav}", flush=True)
                continue
            t0 = time.perf_counter()
            audio = whisper.load_audio(str(wav))
            feats = processor.feature_extractor(
                audio, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(args.device, dtype=dtype)
            with torch.inference_mode():
                prob = first_step_no_speech_prob(model, feats, start_id, no_speech_id)
                hyp, avg_logprob = ("", None)
                if not args.no_generate:
                    hyp, avg_logprob = generate_text(model, processor, feats)
            item = {
                **rec,
                "hyp": hyp,
                "no_speech_prob": prob,
                "avg_logprob": avg_logprob,
                "compression_ratio": compression_ratio(hyp),
                "seconds": time.perf_counter() - t0,
            }
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
            out.flush()
            results.append(item)
            extra = ""
            if i == 1:
                with torch.inference_mode():
                    top = first_step_logits(model, feats, start_id).float().softmax(dim=-1)[0]
                    values, indices = torch.topk(top, k=5)
                extra = " top5=" + ", ".join(
                    f"{tokenizer.convert_ids_to_tokens(int(idx))}={float(val):.3e}"
                    for val, idx in zip(values, indices)
                )
            print(
                f"[{i}/{len(rows)}] {rec.get('bucket')} p_no={prob:.3e} "
                f"hyp={hyp[:40]!r}{extra}",
                flush=True,
            )

    summary = summarize(results)
    summary.update(
        {
            "manifest": args.manifest,
            "adapter": args.adapter or None,
            "model": args.model,
            "external_vad": None,
            "out": str(out_path),
        }
    )
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
