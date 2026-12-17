#!/usr/bin/env python3
"""Build the equal-size, duplicate-free H3-A no-AliMeeting ablation manifests.

The released H3-A full mix contains 60,000 rows.  Common Voice zh-CN has only
29,699 unique train rows, so this control keeps every CV row and samples 30,301
unique AISHELL rows.  It also derives the two-domain dev manifest by removing
AliMeeting from the frozen H3-A dev manifest.  Test/evaluation-only rows are
never admitted to training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from reproduction.evaluation.eval_data_utils import is_eval_only_row


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing manifest: {path}")
    rows = []
    for number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{number}: invalid JSON: {exc}") from exc
        if not row.get("id") or not row.get("wav") or row.get("text") is None:
            raise SystemExit(f"{path}:{number}: missing id/wav/text")
        rows.append(row)
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def audio_key(row: dict) -> str:
    return str(Path(str(row["wav"])).expanduser().resolve(strict=False))


def assert_unique(rows: list[dict], label: str) -> None:
    seen: dict[str, str] = {}
    for row in rows:
        key = audio_key(row)
        if key in seen:
            raise SystemExit(
                f"{label}: duplicate audio {key} "
                f"(ids {seen[key]!r} and {row.get('id')!r})"
            )
        seen[key] = str(row.get("id"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aishell-train", default="data/h3/aishell_train_60000.jsonl")
    parser.add_argument(
        "--cv-train",
        default="data/h2/common_voice_26_zhcn/common_voice_26_zhcn_train.jsonl",
    )
    parser.add_argument("--full-dev", default="data/h3/h3a_dev_ali_cv_aishell.jsonl")
    parser.add_argument(
        "--train-out",
        default="data/h3/h3a_noali_train_aishell30301_cv29699.jsonl",
    )
    parser.add_argument(
        "--dev-out", default="data/h3/h3a_noali_dev_aishell_cv.jsonl"
    )
    parser.add_argument("--total-train", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument(
        "--require-audio",
        action="store_true",
        help="also require every materialized audio path to exist",
    )
    args = parser.parse_args()

    aishell = read_jsonl(Path(args.aishell_train))
    cv = read_jsonl(Path(args.cv_train))
    full_dev = read_jsonl(Path(args.full_dev))

    for label, rows, source in (
        ("AISHELL train", aishell, "aishell"),
        ("CV train", cv, "common_voice_26_zhcn"),
    ):
        assert_unique(rows, label)
        for row in rows:
            if str(row.get("split", "")).lower() != "train":
                raise SystemExit(f"{label}: non-train row {row.get('id')!r}")
            if is_eval_only_row(row):
                raise SystemExit(f"{label}: eval-only row {row.get('id')!r}")
            if row.get("source") != source:
                raise SystemExit(
                    f"{label}: unexpected source={row.get('source')!r} "
                    f"for {row.get('id')!r}"
                )

    n_cv = len(cv)
    n_aishell = args.total_train - n_cv
    if args.total_train <= 0 or n_aishell <= 0:
        raise SystemExit(
            f"total_train={args.total_train} cannot accommodate {n_cv} CV rows"
        )
    if len(aishell) < n_aishell:
        raise SystemExit(f"need {n_aishell} AISHELL rows, only {len(aishell)} available")

    rng = random.Random(args.seed)
    train = rng.sample(aishell, n_aishell) + list(cv)
    rng.shuffle(train)
    assert_unique(train, "noAli train")

    allowed_dev_sources = {"aishell", "common_voice_26_zhcn"}
    dev = [row for row in full_dev if row.get("source") in allowed_dev_sources]
    if Counter(row.get("source") for row in dev) != Counter(
        {"aishell": 1000, "common_voice_26_zhcn": 1000}
    ):
        raise SystemExit(
            "expected frozen dev to contain exactly 1000 AISHELL and 1000 CV rows"
        )
    for row in dev:
        if not is_eval_only_row(row):
            raise SystemExit(f"dev row lacks evaluation-only marker: {row.get('id')!r}")
    assert_unique(dev, "noAli dev")

    overlap = {audio_key(row) for row in train} & {audio_key(row) for row in dev}
    if overlap:
        raise SystemExit(f"train/dev audio overlap: {next(iter(overlap))}")
    if args.require_audio:
        missing = [audio_key(row) for row in train + dev if not Path(audio_key(row)).is_file()]
        if missing:
            raise SystemExit(f"missing materialized audio ({len(missing)}), first={missing[0]}")

    train_out, dev_out = Path(args.train_out), Path(args.dev_out)
    write_jsonl(train_out, train)
    write_jsonl(dev_out, dev)
    summary = {
        "kind": "h3a_noali_unique_equal_manifest_budget",
        "seed": args.seed,
        "speed_perturbation": False,
        "train": {
            "path": str(train_out),
            "n": len(train),
            "sha256": sha256(train_out),
            "unique_audio": len({audio_key(row) for row in train}),
            "by_source": dict(Counter(row.get("source") for row in train)),
        },
        "dev": {
            "path": str(dev_out),
            "n": len(dev),
            "sha256": sha256(dev_out),
            "unique_audio": len({audio_key(row) for row in dev}),
            "by_source": dict(Counter(row.get("source") for row in dev)),
        },
        "sampling": {
            "aishell": f"{n_aishell} sampled without replacement",
            "common_voice_26_zhcn": f"all {n_cv} unique rows",
            "alimeeting": 0,
        },
        "test_rows_in_train": sum(
            str(row.get("split", "")).lower() == "test" for row in train
        ),
        "evaluation_only_in_train": sum(is_eval_only_row(row) for row in train),
        "train_dev_overlap": 0,
    }
    summary_out = train_out.with_suffix(".summary.json")
    summary_out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
