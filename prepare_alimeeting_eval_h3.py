#!/usr/bin/env python3
"""Materialize AliMeeting official near-field Eval intervals as H3 dev clips."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
from pathlib import Path


INTERVAL_RE = re.compile(
    r"xmin\s*=\s*([0-9.]+)\s+xmax\s*=\s*([0-9.]+)\s+text\s*=\s*\"([^\"]*)\""
)


def clean_text(value: str) -> str:
    text = re.sub(r"\s+", "", value).strip()
    return text if re.search(r"[\u3400-\u9fffA-Za-z0-9]", text) else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-near-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--max-seconds", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    root = Path(args.eval_near_root)
    audio_root = root / "audio_dir"
    textgrid_root = root / "textgrid_dir"
    out_dir = Path(args.out_dir)
    manifest = Path(args.manifest)
    if not audio_root.is_dir() or not textgrid_root.is_dir():
        raise SystemExit(f"missing audio_dir/textgrid_dir under {root}")
    if not 0 < args.min_seconds <= args.max_seconds <= 30:
        raise SystemExit("invalid duration range")

    rows: list[dict] = []
    jobs: list[tuple[Path, float, float, Path]] = []
    for tg in sorted(textgrid_root.glob("*.TextGrid")):
        source_wav = audio_root / f"{tg.stem}.wav"
        if not source_wav.is_file():
            raise SystemExit(f"missing paired WAV: {source_wav}")
        content = tg.read_text(encoding="utf-8", errors="ignore")
        for index, match in enumerate(INTERVAL_RE.finditer(content)):
            start, end = float(match.group(1)), float(match.group(2))
            duration = end - start
            text = clean_text(match.group(3))
            if not text or not args.min_seconds <= duration <= args.max_seconds:
                continue
            uid = f"{tg.stem}__{index:05d}"
            clip = (out_dir / f"{uid}.flac").resolve()
            rows.append(
                {
                    "id": uid,
                    "wav": str(clip),
                    "text": text,
                    "source": "alimeeting",
                    "source_recording": tg.stem,
                    "source_wav": str(source_wav.resolve()),
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(duration, 3),
                    "split": "dev",
                    "kind": "h3_alimeeting_dev",
                    "evaluation_only": True,
                    "do_not_train": True,
                    "training_use": False,
                }
            )
            jobs.append((source_wav, start, end, clip))
    if not rows:
        raise SystemExit("no eligible Eval_Ali_near intervals")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)

    def materialize(job: tuple[Path, float, float, Path]) -> tuple[bool, str]:
        source_wav, start, end, clip = job
        if clip.is_file() and clip.stat().st_size > 0:
            return False, str(clip)
        temporary = clip.with_suffix(".flac.part")
        temporary.unlink(missing_ok=True)
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(source_wav),
            "-map", "0:a:0", "-ac", "1", "-ar", "16000",
            "-c:a", "flac", "-f", "flac", str(temporary),
        ]
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode or not temporary.is_file() or temporary.stat().st_size == 0:
            temporary.unlink(missing_ok=True)
            return False, f"ffmpeg failed for {source_wav}: {result.stderr.strip()}"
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

    temporary_manifest = manifest.with_suffix(manifest.suffix + ".tmp")
    with temporary_manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary_manifest.replace(manifest)
    print(json.dumps({
        "n": len(rows),
        "hours": round(sum(row["duration"] for row in rows) / 3600, 3),
        "source_recordings": len({row["source_recording"] for row in rows}),
        "manifest": str(manifest),
        "out_dir": str(out_dir),
        "split": "dev",
        "evaluation_only": True,
        "do_not_train": True,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
