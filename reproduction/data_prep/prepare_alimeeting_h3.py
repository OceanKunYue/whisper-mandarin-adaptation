#!/usr/bin/env python3
"""Materialize a deterministic AliMeeting-near subset as short FLAC clips."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import subprocess
from pathlib import Path


def usable_text(value: object) -> str:
    text = re.sub(r"\s+", "", str(value or "")).strip()
    if not text or not re.search(r"[\u3400-\u9fffA-Za-z0-9]", text):
        return ""
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selection-json", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20260911)
    args = ap.parse_args()

    selection_path = Path(args.selection_json)
    source_root = Path(args.source_root)
    out_dir = Path(args.out_dir)
    manifest = Path(args.manifest)
    if not selection_path.is_file():
        raise SystemExit(f"missing selection metadata: {selection_path}")
    if args.n <= 0 or args.workers <= 0:
        raise SystemExit("--n and --workers must be positive")

    sources = json.loads(selection_path.read_text(encoding="utf-8"))
    candidates: list[dict] = []
    missing_sources: list[Path] = []
    for source in sources:
        stem = str(source["stem"])
        wav = source_root / f"{stem}.wav"
        if not wav.is_file():
            missing_sources.append(wav)
            continue
        for index, segment in enumerate(source["segments"]):
            start = float(segment["start"])
            end = float(segment["end"])
            duration = end - start
            text = usable_text(segment.get("text"))
            if text and 1.0 <= duration <= 15.0:
                candidates.append(
                    {
                        "stem": stem,
                        "segment_index": index,
                        "source_wav": wav,
                        "start": start,
                        "end": end,
                        "duration": duration,
                        "text": text,
                    }
                )
    if missing_sources:
        raise SystemExit(
            f"missing {len(missing_sources)} selected source WAVs; first: {missing_sources[0]}"
        )
    if len(candidates) < args.n:
        raise SystemExit(f"only {len(candidates)} usable segments for requested n={args.n}")

    random.Random(args.seed).shuffle(candidates)
    chosen = candidates[: args.n]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    jobs: list[tuple[dict, Path]] = []
    for item in chosen:
        uid = f"{item['stem']}__{item['segment_index']:05d}"
        clip = (out_dir / f"{uid}.flac").resolve()
        rows.append(
            {
                "id": uid,
                "wav": str(clip),
                "text": item["text"],
                "source": "alimeeting",
                "source_recording": item["stem"],
                "source_wav": str(item["source_wav"].resolve()),
                "start": round(item["start"], 3),
                "end": round(item["end"], 3),
                "duration": round(item["duration"], 3),
                "split": "train",
                "kind": "h3_alimeeting_train",
                "evaluation_only": False,
                "do_not_train": False,
                "training_use": True,
            }
        )
        jobs.append((item, clip))

    def materialize(job: tuple[dict, Path]) -> tuple[bool, str]:
        item, clip = job
        if clip.is_file() and clip.stat().st_size > 0:
            return False, str(clip)
        temporary = clip.with_suffix(".flac.part")
        temporary.unlink(missing_ok=True)
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{item['start']:.3f}", "-to", f"{item['end']:.3f}",
            "-i", str(item["source_wav"]), "-map", "0:a:0",
            "-ac", "1", "-ar", "16000", "-c:a", "flac", "-f", "flac",
            str(temporary),
        ]
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode != 0 or not temporary.is_file() or temporary.stat().st_size == 0:
            temporary.unlink(missing_ok=True)
            return False, f"ffmpeg failed for {item['stem']}: {result.stderr.strip()}"
        temporary.replace(clip)
        return True, str(clip)

    created = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(materialize, job) for job in jobs]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            made, message = future.result()
            if not made and not Path(message).is_file():
                raise SystemExit(message)
            created += int(made)
            if done % 100 == 0 or done == len(futures):
                print(f"clips {done}/{len(futures)} newly_created={created}", flush=True)

    missing = [row["wav"] for row in rows if not Path(row["wav"]).is_file()]
    if missing:
        raise SystemExit(f"missing {len(missing)} output clips; first: {missing[0]}")
    temporary_manifest = manifest.with_suffix(manifest.suffix + ".tmp")
    with temporary_manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_manifest.replace(manifest)
    print(
        json.dumps(
            {
                "n": len(rows),
                "hours": round(sum(row["duration"] for row in rows) / 3600, 3),
                "source_recordings": len({row["source_recording"] for row in rows}),
                "manifest": str(manifest),
                "out_dir": str(out_dir),
                "seed": args.seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
