#!/usr/bin/env python3
"""Prepare public-only H2 train/dev manifests with strict split guards.

AISHELL train rows are recovered from an existing mixed manifest by selecting
source=aishell; AISHELL dev comes directly from its official transcript. Extra
public train/dev manifests, such as Common Voice, can then be combined without
allowing any test or evaluation-only row into training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from reproduction.evaluation.eval_data_utils import is_eval_only_row

CLOUD = Path(".")
AISHELL = Path("data/aishell-1/data_aishell")
SEED = 20260909


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing manifest: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_transcript(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise SystemExit(f"missing transcript: {path}")
    out = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 2:
                out[parts[0]] = "".join(parts[1:])
    return out


def reject_unsafe(rec: dict, src: str, expected_split: str) -> None:
    uid = str(rec.get("id") or "")
    wav = str(rec.get("wav") or "")
    split = str(rec.get("split") or "").lower()
    if is_eval_only_row(rec):
        raise SystemExit(f"{src}: refusing evaluation-only row {uid}")
    if split != expected_split:
        raise SystemExit(f"{src}: {uid} split={split!r}, expected {expected_split!r}")
    path_parts = {part.lower() for part in Path(wav).parts}
    if expected_split == "train" and path_parts.intersection(
        {"test", "dev", "validation", "test_net", "test_meeting"}
    ):
        raise SystemExit(f"{src}: refusing non-train audio path for {uid}: {wav}")


def canonical_row(rec: dict, split: str) -> dict:
    wav = Path(str(rec.get("wav") or ""))
    text = str(rec.get("text") or rec.get("text_gold") or "").strip()
    uid = str(rec.get("id") or wav.stem)
    if not uid or not text or not wav.is_file():
        raise SystemExit(f"invalid {split} row id={uid!r} wav={wav} text={text!r}")
    return {
        "id": uid,
        "wav": str(wav.resolve()),
        "text": text,
        "source": "aishell",
        "split": split,
        "kind": f"aishell_h2_{split}",
        "speaker_id": str(rec.get("speaker_id") or rec.get("speaker") or uid[:12]),
        "public_dataset": "AISHELL-1",
        "evaluation_only": split != "train",
        "do_not_train": split != "train",
        "training_use": split == "train",
    }


def build_train(mix: Path, cap: int, seed: int) -> list[dict]:
    selected = []
    seen = set()
    for rec in read_jsonl(mix):
        if rec.get("source") != "aishell":
            continue
        reject_unsafe(rec, str(mix), "train")
        row = canonical_row(rec, "train")
        key = str(Path(row["wav"]).resolve())
        if key not in seen:
            selected.append(row)
            seen.add(key)
    if not selected:
        raise SystemExit(f"{mix}: no source=aishell train rows")
    rng = random.Random(seed)
    rng.shuffle(selected)
    if cap > 0:
        selected = selected[:cap]
    selected.sort(key=lambda row: row["id"])
    return selected


def build_dev(wav_root: Path, transcript: Path, cap: int, seed: int) -> list[dict]:
    texts = load_transcript(transcript)
    rows = []
    for wav in sorted(wav_root.rglob("*.wav")):
        uid = wav.stem
        text = texts.get(uid)
        if not text:
            continue
        rec = {
            "id": uid,
            "wav": str(wav),
            "text": text,
            "source": "aishell",
            "split": "dev",
            "speaker_id": wav.parent.name,
        }
        reject_unsafe(rec, str(wav_root), "dev")
        rows.append(canonical_row(rec, "dev"))
    if not rows:
        raise SystemExit(f"no transcript/WAV overlap under {wav_root}")
    rng = random.Random(seed)
    rng.shuffle(rows)
    if cap > 0:
        rows = rows[:cap]
    rows.sort(key=lambda row: row["id"])
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_extra_public(path: Path, split: str) -> list[dict]:
    rows = []
    allowed = {"dev", "validation"} if split == "dev" else {"train"}
    for rec in read_jsonl(path):
        uid = str(rec.get("id") or "")
        actual = str(rec.get("split") or "").lower()
        if actual not in allowed:
            raise SystemExit(f"{path}: row {uid} split={actual!r}, expected {sorted(allowed)}")
        if split == "train" and is_eval_only_row(rec):
            raise SystemExit(f"{path}: refusing eval-only training row {uid}")
        if not rec.get("public_dataset"):
            raise SystemExit(f"{path}: row {uid} has no public_dataset provenance")
        wav = Path(str(rec.get("wav") or ""))
        if not wav.is_file():
            raise SystemExit(f"{path}: missing audio for {uid}: {wav}")
        if not str(rec.get("text") or "").strip():
            raise SystemExit(f"{path}: empty transcript for {uid}")
        rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mix", default=str(CLOUD / "data" / "ft_mix_knife3.jsonl"))
    ap.add_argument("--aishell-dev-wav", default=str(AISHELL / "wav" / "dev"))
    ap.add_argument(
        "--transcript", default=str(AISHELL / "transcript" / "aishell_transcript_v0.8.txt")
    )
    ap.add_argument("--train-out", default=str(CLOUD / "data" / "h2" / "aishell_train_60000.jsonl"))
    ap.add_argument("--dev-out", default=str(CLOUD / "data" / "h2" / "aishell_dev_1000.jsonl"))
    ap.add_argument("--train-cap", type=int, default=60000)
    ap.add_argument("--dev-cap", type=int, default=1000)
    ap.add_argument("--extra-train", action="append", default=[])
    ap.add_argument("--extra-dev", action="append", default=[])
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    train = build_train(Path(args.mix), args.train_cap, args.seed)
    dev = build_dev(Path(args.aishell_dev_wav), Path(args.transcript), args.dev_cap, args.seed)
    for path in args.extra_train:
        train.extend(load_extra_public(Path(path), "train"))
    for path in args.extra_dev:
        dev.extend(load_extra_public(Path(path), "dev"))
    random.Random(args.seed).shuffle(train)
    random.Random(args.seed + 1).shuffle(dev)
    train_wavs = {row["wav"] for row in train}
    overlap = train_wavs.intersection(row["wav"] for row in dev)
    if overlap:
        raise SystemExit(f"train/dev audio overlap: {next(iter(overlap))}")

    train_out, dev_out = Path(args.train_out), Path(args.dev_out)
    write_jsonl(train_out, train)
    write_jsonl(dev_out, dev)
    summary = {
        "kind": "h2_public_pilot_manifests",
        "seed": args.seed,
        "train": {"path": str(train_out), "n": len(train), "sha256": sha256(train_out)},
        "dev": {"path": str(dev_out), "n": len(dev), "sha256": sha256(dev_out)},
        "by_source": dict(Counter(row["source"] for row in train)),
        "dev_by_source": dict(Counter(row["source"] for row in dev)),
        "public_only": True,
        "test_rows": 0,
        "note": "H2 pilot A/B selection only; public test sets remain untouched.",
    }
    summary_path = train_out.parent / "h2_public_pilot_manifests.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
