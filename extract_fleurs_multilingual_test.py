#!/usr/bin/env python3
"""Create fixed, evaluation-only FLEURS test subsets for Japanese and German."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

LANGUAGES = ("ja_jp", "de_de")
MEDIA_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".opus"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/eval_fleurs_multilingual_test")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    args = parser.parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be positive")

    from datasets import Audio, load_dataset

    root = Path(args.out)
    for config in args.languages:
        audio_dir = root / config / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        dataset = load_dataset("google/fleurs", config, split="test")
        dataset = dataset.cast_column("audio", Audio(decode=False))
        rows = []
        for index, row in enumerate(dataset):
            if index >= args.limit:
                break
            audio = row.get("audio") or {}
            suffix = Path(str(audio.get("path") or "")).suffix.lower()
            if suffix not in MEDIA_SUFFIXES:
                suffix = ".wav"
            path = audio_dir / f"{config}_test_{index:04d}{suffix}"
            if not path.is_file():
                blob = audio.get("bytes")
                if not blob:
                    raise SystemExit(f"missing audio bytes for {config} row {index}")
                path.write_bytes(blob)
            gold = str(row.get("transcription") or row.get("raw_transcription") or "").strip()
            if gold:
                rows.append({
                    "id": path.stem,
                    "wav": str(path.resolve()),
                    "text_gold": gold,
                    "dataset": "google/fleurs",
                    "config": config,
                    "split": "test",
                    "do_not_train": True,
                })

        manifest = root / config / f"fleurs_{config}_test.jsonl"
        manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        manifest.with_suffix(".summary.json").write_text(
            json.dumps({
                "n": len(rows),
                "dataset": "google/fleurs",
                "config": config,
                "split": "test",
                "selection": f"first {args.limit} rows in official dataset order",
                "gold_field": "transcription",
                "do_not_train": True,
                "manifest": str(manifest),
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"{config}: wrote {len(rows)} rows to {manifest}", flush=True)


if __name__ == "__main__":
    main()
