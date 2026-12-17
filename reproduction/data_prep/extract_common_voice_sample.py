#!/usr/bin/env python3
"""Extract validated.tsv plus a speaker-capped clip sample from Common Voice tar.gz.

Does not unpack the full archive. Writes sample_4000.tsv, clip list, and mp3s.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import tarfile
from collections import Counter
from pathlib import Path

DEFAULT_TAR = (
    "data/common_voice_zh-CN/"
    "1781720596451-cv-corpus-26.0-2026-06-12-zh-CN.tar.gz"
)
DEFAULT_OUT = "data/common_voice_zh-CN"
SEED = 20260903
N_SAMPLE = 4000
MAX_PER_SPEAKER = 3


def iter_members(tf: tarfile.TarFile):
    while True:
        member = tf.next()
        if member is None:
            return
        yield member


def norm_name(name: str) -> str:
    return name.replace("\\", "/").lstrip("./")


def extract_member(tf: tarfile.TarFile, member: tarfile.TarInfo, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    try:
        tf.extract(member, path=dest, filter="data")
    except TypeError:
        tf.extract(member, path=dest)
    return dest / member.name


def find_and_extract_tsvs(tar_path: Path, dest: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in iter_members(tf):
            name = norm_name(member.name)
            if name.endswith(".tsv") and member.isfile():
                out = extract_member(tf, member, dest)
                found[Path(name).name] = out
                print(f"extracted tsv {out}", flush=True)
            if "/clips/" in name:
                break
    if "validated.tsv" not in found:
        raise SystemExit("validated.tsv not found near the start of the archive")
    return found


def tsv_paths(tsv_path: Path | None) -> set[str]:
    if tsv_path is None or not tsv_path.is_file():
        return set()
    out: set[str] = set()
    with tsv_path.open(encoding="utf-8") as handle:
        for raw in csv.DictReader(handle, delimiter="\t"):
            path = (raw.get("path") or "").strip()
            if path:
                out.add(path)
    return out


def sample_rows(
    tsv_path: Path,
    n: int,
    max_per_speaker: int,
    seed: int,
    blocked_paths: set[str],
) -> list[dict]:
    rows: list[dict] = []
    with tsv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for raw in reader:
            sentence = (raw.get("sentence") or "").strip()
            path = (raw.get("path") or "").strip()
            client_id = (raw.get("client_id") or "").strip()
            if not sentence or not path or path in blocked_paths:
                continue
            rows.append(
                {
                    "path": path,
                    "sentence": sentence,
                    "client_id": client_id,
                }
            )
    rng = random.Random(seed)
    rng.shuffle(rows)
    picked: list[dict] = []
    seen: Counter[str] = Counter()
    for row in rows:
        cid = row["client_id"] or f"anon:{row['path']}"
        if seen[cid] >= max_per_speaker:
            continue
        seen[cid] += 1
        picked.append(row)
        if len(picked) >= n:
            break
    if len(picked) < n:
        raise SystemExit(f"only sampled {len(picked)} validated rows, want {n}")
    return picked


def archive_clip_name(validated: Path, dest: Path, clip_file: str) -> str:
    rel_zh = validated.parent.relative_to(dest).as_posix()
    return f"{rel_zh}/clips/{clip_file}"


def extract_clips(tar_path: Path, dest: Path, wanted: set[str]) -> int:
    found = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in iter_members(tf):
            name = norm_name(member.name)
            if name not in wanted or not member.isfile():
                continue
            extract_member(tf, member, dest)
            found += 1
            if found % 200 == 0 or found == len(wanted):
                print(f"extracted clips {found}/{len(wanted)}", flush=True)
            if found >= len(wanted):
                break
    return found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=DEFAULT_TAR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n", type=int, default=N_SAMPLE)
    ap.add_argument("--max-per-speaker", type=int, default=MAX_PER_SPEAKER)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    tar_path = Path(args.tar)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    if not tar_path.is_file():
        raise SystemExit(f"missing tar: {tar_path}")

    print(f"tar={tar_path} out={dest} n={args.n}", flush=True)
    tsvs = find_and_extract_tsvs(tar_path, dest)
    validated = tsvs["validated.tsv"]
    blocked = tsv_paths(tsvs.get("test.tsv")) | tsv_paths(tsvs.get("dev.tsv"))
    print(
        f"blocking official split clips: test={len(tsv_paths(tsvs.get('test.tsv')))} "
        f"dev={len(tsv_paths(tsvs.get('dev.tsv')))}",
        flush=True,
    )
    picked = sample_rows(
        validated, args.n, args.max_per_speaker, args.seed, blocked
    )
    wanted = {archive_clip_name(validated, dest, row["path"]) for row in picked}

    list_path = dest / "sample_4000_tar_paths.txt"
    tsv_out = dest / "sample_4000.tsv"
    list_path.write_text("".join(f"{name}\n" for name in sorted(wanted)), encoding="utf-8")
    with tsv_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["path", "sentence", "client_id"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(picked)

    print(f"second pass: extract {len(wanted)} clips", flush=True)
    found = extract_clips(tar_path, dest, wanted)
    missing = [name for name in sorted(wanted) if not (dest / name).is_file()]
    summary = {
        "tar": str(tar_path),
        "validated_tsv": str(validated),
        "blocked_official_dev_test": len(blocked),
        "n_requested": args.n,
        "n_sampled": len(picked),
        "n_extracted": found,
        "n_missing": len(missing),
        "speakers": len({row["client_id"] for row in picked}),
        "seed": args.seed,
        "max_per_speaker": args.max_per_speaker,
        "missing_head": missing[:10],
    }
    (dest / "sample_4000.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if missing:
        raise SystemExit(f"missing {len(missing)} clips; see sample_4000.summary.json")


if __name__ == "__main__":
    main()
