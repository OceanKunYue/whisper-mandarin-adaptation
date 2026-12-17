#!/usr/bin/env python3
"""Prepare WenetSpeech TEST_NET and TEST_MEETING without loading its JSON in RAM.

Two phases are intentionally separate:

1. ``manifest`` streams WenetSpeech.json, applies the public Issue 63 TEST_NET
   text corrections, and writes segment metadata only for the two eval splits.
2. ``materialize`` cuts those segments to 16 kHz mono PCM WAV and writes the
   JSONL consumed by this repository's Whisper and Qwen3 evaluation scripts.

The outputs are evaluation-only and must never be used for training.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


SPLITS = {
    "test_net": ("TEST_NET", "audio/test_net/"),
    "test_meeting": ("TEST_MEETING", "audio/test_meeting/"),
}
EXPECTED_ISSUE63_CORRECTIONS = 30
EVAL_FIELDS = {
    "evaluation_only": True,
    "do_not_train": True,
    "training_use": False,
}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - dataset integrity, not security
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def iter_embedded_json_objects(text: str) -> Iterator[dict[str, Any]]:
    """Yield JSON objects embedded in prose without assuming one object per line."""
    decoder = json.JSONDecoder()
    cursor = 0
    while True:
        start = text.find("{", cursor)
        if start < 0:
            return
        try:
            value, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            cursor = start + 1
            continue
        cursor = start + consumed
        if isinstance(value, dict):
            yield value


def load_issue63_corrections(path: Path) -> tuple[dict[str, str], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    corrections: dict[str, str] = {}
    duplicate_count = 0
    for comment in payload.get("comments") or []:
        for item in iter_embedded_json_objects(str(comment.get("body") or "")):
            sid = item.get("key")
            text = item.get("text")
            if not isinstance(sid, str) or not isinstance(text, str):
                continue
            if not sid.startswith("TEST_NET_"):
                raise ValueError(f"Issue 63 correction is not TEST_NET: {sid}")
            if sid in corrections:
                duplicate_count += 1
                if corrections[sid] != text:
                    raise ValueError(f"conflicting Issue 63 correction for {sid}")
            corrections[sid] = text
    metadata = {
        "issue_number": payload.get("number"),
        "issue_title": payload.get("title"),
        "issue_state": payload.get("state"),
        "issue_updated_at": payload.get("updated_at"),
        "sha256": sha256_file(path),
        "unique_corrections": len(corrections),
        "duplicate_mentions": duplicate_count,
    }
    return corrections, metadata


def select_split(relative_audio_path: str) -> str | None:
    for split, (_, prefix) in SPLITS.items():
        if relative_audio_path.startswith(prefix):
            return split
    return None


def segment_row(
    audio: dict[str, Any],
    segment: dict[str, Any],
    split: str,
    source_audio: Path,
    corrections: dict[str, str],
) -> dict[str, Any]:
    sid = str(segment["sid"])
    start = float(segment["begin_time"])
    end = float(segment["end_time"])
    original_text = str(segment["text"])
    corrected = sid in corrections
    text = corrections.get(sid, original_text)
    if not sid or end <= start or not text:
        raise ValueError(
            f"invalid segment sid={sid!r} start={start} end={end} text={text!r}"
        )
    row: dict[str, Any] = {
        "id": sid,
        "aid": str(audio["aid"]),
        "source_audio": str(source_audio.resolve()),
        "start": start,
        "end": end,
        "duration": round(end - start, 6),
        "text_gold": text,
        "split": split,
        "subset": SPLITS[split][0],
        "source": "WenetSpeech-0.1.0",
        "issue63_corrected": corrected,
        **EVAL_FIELDS,
    }
    if corrected:
        row["text_gold_original"] = original_text
        row["correction_source"] = "wenet-e2e/WenetSpeech#63"
    return row


def build_manifests(args: argparse.Namespace) -> None:
    try:
        import ijson
    except ImportError as exc:
        raise SystemExit("ijson is required: python -m pip install ijson") from exc

    label = Path(args.label).resolve()
    audio_root = Path(args.audio_root).resolve()
    issue63 = Path(args.issue63).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    corrections, correction_meta = load_issue63_corrections(issue63)
    if len(corrections) != args.expected_corrections:
        raise SystemExit(
            f"expected {args.expected_corrections} unique Issue 63 corrections, "
            f"found {len(corrections)}"
        )

    tmp_paths = {split: output_dir / f"{split}.segments.jsonl.tmp" for split in SPLITS}
    final_paths = {split: output_dir / f"{split}.segments.jsonl" for split in SPLITS}
    handles = {split: path.open("w", encoding="utf-8") for split, path in tmp_paths.items()}
    recording_counts: Counter[str] = Counter()
    segment_counts: Counter[str] = Counter()
    subset_skipped: Counter[str] = Counter()
    duration_seconds: Counter[str] = Counter()
    corrected_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_corrections: set[str] = set()
    missing_audio: list[str] = []
    md5_checked = 0

    try:
        with label.open("rb") as source:
            for audio_index, audio in enumerate(ijson.items(source, "audios.item"), 1):
                relative_path = str(audio.get("path") or "")
                split = select_split(relative_path)
                if split is None:
                    if audio_index % 10000 == 0:
                        print(f"scanned_audio_objects={audio_index}", flush=True)
                    continue

                source_audio = audio_root / relative_path
                if not source_audio.is_file():
                    missing_audio.append(str(source_audio))
                    continue
                if args.verify_audio_md5:
                    expected_md5 = str(audio.get("md5") or "")
                    actual_md5 = md5_file(source_audio)
                    if not expected_md5 or actual_md5 != expected_md5:
                        raise ValueError(
                            f"audio MD5 mismatch: {relative_path} "
                            f"expected={expected_md5} actual={actual_md5}"
                        )
                    md5_checked += 1

                recording_counts[split] += 1
                expected_subset = SPLITS[split][0]
                for segment in audio.get("segments") or []:
                    subsets = {str(value) for value in segment.get("subsets") or []}
                    if expected_subset not in subsets:
                        subset_skipped[split] += 1
                        continue
                    row = segment_row(audio, segment, split, source_audio, corrections)
                    sid = row["id"]
                    if sid in seen_ids:
                        raise ValueError(f"duplicate segment id: {sid}")
                    seen_ids.add(sid)
                    if row["issue63_corrected"]:
                        seen_corrections.add(sid)
                        corrected_counts[split] += 1
                    handles[split].write(json.dumps(row, ensure_ascii=False) + "\n")
                    segment_counts[split] += 1
                    duration_seconds[split] += row["duration"]

                selected_recordings = sum(recording_counts.values())
                if selected_recordings % 25 == 0:
                    print(
                        f"selected_recordings={selected_recordings} "
                        f"test_net_segments={segment_counts['test_net']} "
                        f"test_meeting_segments={segment_counts['test_meeting']}",
                        flush=True,
                    )
    except Exception:
        for handle in handles.values():
            handle.close()
        for path in tmp_paths.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()

    missing_corrections = sorted(set(corrections) - seen_corrections)
    errors = []
    if missing_audio:
        errors.append(f"missing audio files: {len(missing_audio)}")
    if missing_corrections:
        errors.append(f"Issue 63 corrections not found in TEST_NET: {len(missing_corrections)}")
    for split in SPLITS:
        if not recording_counts[split] or not segment_counts[split]:
            errors.append(f"empty split: {split}")
    if errors:
        for path in tmp_paths.values():
            path.unlink(missing_ok=True)
        raise SystemExit("; ".join(errors))

    for split in SPLITS:
        os.replace(tmp_paths[split], final_paths[split])

    label_sha256 = args.label_sha256 or sha256_file(label)
    summary = {
        "kind": "wenetspeech_eval_manifest",
        "label": str(label),
        "label_version": "0.1.0",
        "label_sha256": label_sha256,
        "audio_root": str(audio_root),
        "issue63": correction_meta,
        "issue63_all_corrections_applied": not missing_corrections,
        "verify_audio_md5": bool(args.verify_audio_md5),
        "audio_md5_checked": md5_checked,
        "missing_audio": missing_audio,
        "splits": {
            split: {
                "recordings": recording_counts[split],
                "segments": segment_counts[split],
                "hours": round(duration_seconds[split] / 3600, 6),
                "issue63_corrected_segments": corrected_counts[split],
                "segments_outside_expected_subset": subset_skipped[split],
                "manifest": str(final_paths[split]),
            }
            for split in SPLITS
        },
        **EVAL_FIELDS,
    }
    summary_path = output_dir / "wenetspeech_eval_manifest.summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {summary_path}", flush=True)


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def materialize(args: argparse.Namespace) -> None:
    try:
        from pydub import AudioSegment
    except ImportError as exc:
        raise SystemExit("pydub is required: python -m pip install pydub") from exc

    manifest = Path(args.manifest).resolve()
    output_root = Path(args.output_root).resolve()
    output_manifest = Path(args.output_manifest).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    tmp_manifest = output_manifest.with_suffix(output_manifest.suffix + ".tmp")

    written = 0
    reused = 0
    total_seconds = 0.0
    source_count = 0
    seen_sources: set[str] = set()
    split_counts: Counter[str] = Counter()

    with tmp_manifest.open("w", encoding="utf-8") as out:
        rows = iter_jsonl(manifest)
        for source_audio, group in itertools.groupby(rows, key=lambda row: row["source_audio"]):
            if source_audio in seen_sources:
                raise ValueError(f"source audio is not contiguous in manifest: {source_audio}")
            seen_sources.add(source_audio)
            source_count += 1
            source_path = Path(source_audio)
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            audio = AudioSegment.from_file(source_path)

            for row in group:
                sid = str(row["id"])
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", sid):
                    raise ValueError(f"unsafe segment id: {sid!r}")
                split = str(row["split"])
                if split not in SPLITS:
                    raise ValueError(f"unexpected split: {split}")
                split_dir = output_root / split
                split_dir.mkdir(parents=True, exist_ok=True)
                wav_path = split_dir / f"{sid}.wav"

                start_ms = int(float(row["start"]) * 1000)
                end_ms = int(float(row["end"]) * 1000)
                if start_ms < 0 or end_ms <= start_ms or end_ms > len(audio) + 100:
                    raise ValueError(
                        f"invalid cut {sid}: {start_ms}:{end_ms} source_ms={len(audio)}"
                    )
                expected_ms = end_ms - start_ms

                if wav_path.is_file() and wav_path.stat().st_size > 44 and not args.overwrite_audio:
                    reused += 1
                else:
                    target = (
                        audio[start_ms:end_ms]
                        .set_frame_rate(16000)
                        .set_channels(1)
                        .set_sample_width(2)
                    )
                    if abs(len(target) - expected_ms) > 2:
                        raise ValueError(
                            f"duration mismatch {sid}: expected_ms={expected_ms} got={len(target)}"
                        )
                    tmp_wav = wav_path.with_suffix(".wav.tmp")
                    target.export(tmp_wav, format="wav")
                    os.replace(tmp_wav, wav_path)
                    written += 1

                final_row = {
                    "id": sid,
                    "wav": str(wav_path),
                    "text_gold": row["text_gold"],
                    "split": split,
                    "source": row["source"],
                    "aid": row["aid"],
                    "source_audio": source_audio,
                    "start": row["start"],
                    "end": row["end"],
                    "duration": row["duration"],
                    "issue63_corrected": bool(row.get("issue63_corrected")),
                    "cut_policy": "pydub_integer_ms_floor_official_process_opus",
                    **EVAL_FIELDS,
                }
                if row.get("issue63_corrected"):
                    final_row["text_gold_original"] = row.get("text_gold_original")
                    final_row["correction_source"] = row.get("correction_source")
                out.write(json.dumps(final_row, ensure_ascii=False) + "\n")
                split_counts[split] += 1
                total_seconds += float(row["duration"])

            if source_count % 25 == 0:
                print(
                    f"sources={source_count} segments={sum(split_counts.values())} "
                    f"written={written} reused={reused}",
                    flush=True,
                )

    os.replace(tmp_manifest, output_manifest)
    summary = {
        "kind": "wenetspeech_materialized_eval",
        "input_manifest": str(manifest),
        "output_manifest": str(output_manifest),
        "output_root": str(output_root),
        "sources": source_count,
        "segments": sum(split_counts.values()),
        "split_counts": dict(split_counts),
        "hours": round(total_seconds / 3600, 6),
        "wav_written": written,
        "wav_reused": reused,
        "cut_policy": "pydub_integer_ms_floor_official_process_opus",
        **EVAL_FIELDS,
    }
    summary_path = output_manifest.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(f"wrote {output_manifest} {summary_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest", help="stream label to eval manifests")
    manifest_parser.add_argument("--label", required=True)
    manifest_parser.add_argument("--audio-root", required=True)
    manifest_parser.add_argument("--issue63", required=True)
    manifest_parser.add_argument("--output-dir", required=True)
    manifest_parser.add_argument("--expected-corrections", type=int, default=EXPECTED_ISSUE63_CORRECTIONS)
    manifest_parser.add_argument(
        "--label-sha256",
        default="",
        help="known SHA256; avoids rereading the 6.2G label after the streaming parse",
    )
    manifest_parser.add_argument("--verify-audio-md5", action="store_true")
    manifest_parser.set_defaults(func=build_manifests)

    materialize_parser = subparsers.add_parser("materialize", help="cut one segment manifest")
    materialize_parser.add_argument("--manifest", required=True)
    materialize_parser.add_argument("--output-root", required=True)
    materialize_parser.add_argument("--output-manifest", required=True)
    materialize_parser.add_argument("--overwrite-audio", action="store_true")
    materialize_parser.set_defaults(func=materialize)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
