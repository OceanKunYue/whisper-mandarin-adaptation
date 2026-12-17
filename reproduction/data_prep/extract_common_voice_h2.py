#!/usr/bin/env python3
"""Extract official Common Voice 26 zh-CN train and a fixed dev sample for H2.

The archive is scanned without unpacking unrelated clips. MP3 files are kept
as-is because the training loader decodes them through ffmpeg. Official test
clips are explicitly checked for split overlap and are never extracted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from reproduction.data_prep.extract_common_voice_sample import archive_clip_name, extract_clips, find_and_extract_tsvs

SEED = 20260909


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for raw in csv.DictReader(handle, delimiter="\t"):
            clip = (raw.get("path") or "").strip()
            text = (raw.get("sentence") or "").strip()
            if clip and text:
                rows.append(
                    {
                        "path": clip,
                        "sentence": text,
                        "client_id": (raw.get("client_id") or "").strip(),
                    }
                )
    return rows


def sample_speaker_capped(rows: list[dict], n: int, seed: int, cap: int) -> list[dict]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    counts: Counter[str] = Counter()
    picked = []
    for row in shuffled:
        speaker = row["client_id"] or f"anonymous:{row['path']}"
        if counts[speaker] >= cap:
            continue
        counts[speaker] += 1
        picked.append(row)
        if len(picked) == n:
            return picked
    raise SystemExit(f"speaker cap {cap} produced only {len(picked)} dev rows; requested {n}")


def make_manifest(rows: list[dict], split: str, tsv: Path, out_root: Path) -> list[dict]:
    manifest = []
    for row in rows:
        rel = archive_clip_name(tsv, out_root, row["path"])
        clip = out_root / rel
        if not clip.is_file():
            raise SystemExit(f"missing extracted clip: {clip}")
        manifest.append(
            {
                "id": f"cv26_{Path(row['path']).stem}",
                "wav": str(clip),
                "text": row["sentence"],
                "source": "common_voice_26_zhcn",
                "split": split,
                "kind": f"common_voice_h2_{split}",
                "speaker_id": row["client_id"],
                "public_dataset": "Common Voice 26.0 zh-CN",
                "license": "CC0-1.0",
                "evaluation_only": split != "train",
                "do_not_train": split != "train",
                "training_use": split == "train",
            }
        )
    return manifest


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tar", required=True, help="local Common Voice zh-CN archive")
    ap.add_argument("--out", default="data/h2/common_voice_26_zhcn")
    ap.add_argument("--train-cap", type=int, default=0, help="0 keeps all official train rows")
    ap.add_argument("--dev-n", type=int, default=1000)
    ap.add_argument("--dev-max-per-speaker", type=int, default=3)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    tar_path, out_root = Path(args.tar), Path(args.out)
    if not tar_path.is_file():
        raise SystemExit(f"missing Common Voice archive: {tar_path}")
    out_root.mkdir(parents=True, exist_ok=True)
    tsvs = find_and_extract_tsvs(tar_path, out_root)
    for required in ("train.tsv", "dev.tsv", "test.tsv"):
        if required not in tsvs:
            raise SystemExit(f"archive is missing official {required}")

    train_all = read_rows(tsvs["train.tsv"])
    dev_all = read_rows(tsvs["dev.tsv"])
    test_all = read_rows(tsvs["test.tsv"])
    train_paths = {row["path"] for row in train_all}
    dev_paths = {row["path"] for row in dev_all}
    test_paths = {row["path"] for row in test_all}
    if train_paths & dev_paths or train_paths & test_paths or dev_paths & test_paths:
        raise SystemExit("official Common Voice train/dev/test clip overlap detected")

    train = list(train_all)
    random.Random(args.seed).shuffle(train)
    if args.train_cap > 0:
        train = train[: args.train_cap]
    dev = sample_speaker_capped(
        dev_all, args.dev_n, args.seed + 1, args.dev_max_per_speaker
    )
    wanted = {
        archive_clip_name(tsvs["train.tsv"], out_root, row["path"]) for row in train
    }
    wanted.update(
        archive_clip_name(tsvs["dev.tsv"], out_root, row["path"]) for row in dev
    )
    print(
        f"official train={len(train_all)} selected_train={len(train)} "
        f"official_dev={len(dev_all)} selected_dev={len(dev)} test_blocked={len(test_all)}",
        flush=True,
    )
    found = extract_clips(tar_path, out_root, wanted)
    if found != len(wanted):
        raise SystemExit(f"extracted {found}/{len(wanted)} selected clips")

    train_manifest = make_manifest(train, "train", tsvs["train.tsv"], out_root)
    dev_manifest = make_manifest(dev, "dev", tsvs["dev.tsv"], out_root)
    train_out = out_root / "common_voice_26_zhcn_train.jsonl"
    dev_out = out_root / "common_voice_26_zhcn_dev_1000.jsonl"
    write_jsonl(train_out, train_manifest)
    write_jsonl(dev_out, dev_manifest)
    summary = {
        "kind": "common_voice_26_zhcn_h2_public",
        "archive": str(tar_path),
        "seed": args.seed,
        "official": {
            "train": len(train_all),
            "dev": len(dev_all),
            "test": len(test_all),
        },
        "selected": {"train": len(train_manifest), "dev": len(dev_manifest), "test": 0},
        "train_manifest": str(train_out),
        "train_manifest_sha256": sha256(train_out),
        "dev_manifest": str(dev_out),
        "dev_manifest_sha256": sha256(dev_out),
        "mp3_kept_without_wav_duplication": True,
        "official_test_extracted": False,
        "do_not_use_test_for_training_or_selection": True,
    }
    summary_path = out_root / "common_voice_26_zhcn_h2.summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
