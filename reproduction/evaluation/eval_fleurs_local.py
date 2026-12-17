#!/usr/bin/env python3
"""Evaluate Qwen3-ASR-0.6B or vanilla Whisper Turbo on local FLEURS JSONL.

The output is evaluation-only, written one row at a time, and resumable. Scores
use the repository's frozen public Mandarin protocol:
Whisper BasicTextNormalizer + removal of spaces + character corpus CER.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from reproduction.evaluation.asr_official_eval import PROTOCOL, corpus_cer, exact_rate, norm, sentence_cer
from reproduction.evaluation.eval_data_utils import eval_only_fields


def choose_device(requested: str) -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def load_jobs(path: Path, limit: int) -> list[dict]:
    jobs = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        wav = Path(row.get("wav") or "")
        gold = str(row.get("text_gold") or row.get("text") or "").strip()
        uid = str(row.get("id") or wav.stem)
        if uid and wav.is_file() and gold:
            jobs.append({"id": uid, "wav": str(wav.resolve()), "text_gold": gold})
    if limit > 0:
        jobs = jobs[:limit]
    if not jobs:
        raise SystemExit(f"no usable rows in {path}")
    return jobs


def repair_and_load_done(path: Path) -> tuple[list[dict], set[str]]:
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
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return rows, {str(row["id"]) for row in rows if row.get("id")}


def load_qwen(checkpoint: str, device: str):
    import torch
    from qwen_asr import Qwen3ASRModel

    dtype = torch.float16 if device in {"mps", "cuda", "cuda:0"} else torch.float32
    model = Qwen3ASRModel.from_pretrained(
        checkpoint,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=1,
        max_new_tokens=256,
    )

    def infer(wav: str) -> str:
        result = model.transcribe(audio=wav, language="Chinese")
        if not result:
            return ""
        item = result[0]
        if isinstance(item, dict):
            return str(item.get("text") or "").strip()
        return str(getattr(item, "text", "") or "").strip()

    return infer


def load_turbo(device: str):
    import whisper

    model = whisper.load_model("turbo", device=device)

    def infer(wav: str) -> str:
        return str(
            model.transcribe(
                wav,
                language="zh",
                task="transcribe",
                fp16=device.startswith("cuda"),
            )["text"]
        ).strip()

    return infer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("qwen3", "turbo"), required=True)
    ap.add_argument("--from-jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--qwen-checkpoint",
        default=str(
            Path.home()
            / ".cache/modelscope/models/Qwen--Qwen3-ASR-0.6B/snapshots/master"
        ),
    )
    args = ap.parse_args()

    manifest = Path(args.from_jsonl)
    out = Path(args.out)
    jobs = load_jobs(manifest, args.limit)
    out.parent.mkdir(parents=True, exist_ok=True)
    previous, done = repair_and_load_done(out) if args.resume else ([], set())
    if out.exists() and not args.resume:
        raise SystemExit(f"{out} exists; pass --resume to continue")

    device = choose_device(args.device)
    print(
        f"model={args.model} device={device} n={len(jobs)} "
        f"resume_kept={len(done)} protocol={PROTOCOL}",
        flush=True,
    )
    if args.model == "qwen3":
        checkpoint = Path(args.qwen_checkpoint)
        model_ref = str(checkpoint) if checkpoint.is_dir() else "Qwen/Qwen3-ASR-0.6B"
        infer = load_qwen(model_ref, device)
    else:
        model_ref = "openai/whisper-large-v3-turbo"
        infer = load_turbo(device)

    mode = "a" if args.resume else "w"
    with out.open(mode, encoding="utf-8") as handle:
        for i, job in enumerate(jobs, 1):
            if job["id"] in done:
                continue
            started = time.perf_counter()
            error = None
            hyp = ""
            try:
                hyp = infer(job["wav"])
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.perf_counter() - started
            cer = None if error else round(sentence_cer(job["text_gold"], hyp), 6)
            row = {
                **job,
                "kind": "fleurs_cmn_hans_cn_test_eval",
                "model": args.model,
                "model_ref": model_ref,
                "hyp_raw": hyp,
                "hyp": norm(hyp),
                "cer": cer,
                "exact": bool(cer == 0.0) if cer is not None else False,
                "seconds": round(elapsed, 3),
                "error": error,
                **eval_only_fields(),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            print(
                f"[{i}/{len(jobs)}] {job['id']} cer={cer} "
                f"{elapsed:.2f}s hyp={hyp[:50]!r} error={error}",
                flush=True,
            )

    rows = [
        json.loads(line)
        for line in out.open(encoding="utf-8")
        if line.strip()
    ]
    good = [row for row in rows if row.get("cer") is not None]
    summary = {
        "n": len(rows),
        "n_ok": len(good),
        "n_fail": len(rows) - len(good),
        "model": args.model,
        "model_ref": model_ref,
        "device": device,
        "from_jsonl": str(manifest),
        "protocol": PROTOCOL,
        "corpus_cer": corpus_cer(good, "text_gold", "hyp"),
        "mean_cer": round(sum(float(row["cer"]) for row in good) / len(good), 6)
        if good
        else None,
        "exact": exact_rate(good, "text_gold", "hyp"),
        "mean_seconds": round(
            sum(float(row["seconds"]) for row in good) / len(good), 3
        )
        if good
        else None,
        "out": str(out),
        **eval_only_fields(),
    }
    out.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
