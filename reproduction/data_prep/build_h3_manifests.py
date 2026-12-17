#!/usr/bin/env python3
"""Build deterministic H3 train/dev manifests from three public corpora.

The input manifests must already contain materialized audio paths. Test and
evaluation-only rows are rejected. No audio augmentation is performed here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from reproduction.evaluation.eval_data_utils import is_eval_only_row


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_checked(path: Path, split: str, source: str) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {source} {split} manifest: {path}")
    allowed = {"dev", "validation"} if split == "dev" else {"train"}
    rows, seen = [], set()
    for number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        actual = str(rec.get("split") or "").lower()
        uid = str(rec.get("id") or "")
        wav = Path(str(rec.get("wav") or ""))
        text = str(rec.get("text") or "").strip()
        if actual not in allowed:
            raise SystemExit(f"{path}:{number}: split={actual!r}, expected {sorted(allowed)}")
        if split == "train" and is_eval_only_row(rec):
            raise SystemExit(f"{path}:{number}: refusing eval-only train row {uid}")
        if not uid or not text or not wav.is_file():
            raise SystemExit(f"{path}:{number}: invalid id/text/wav for {uid!r}: {wav}")
        key = str(wav.resolve())
        if key in seen:
            raise SystemExit(f"{path}:{number}: duplicate audio: {wav}")
        seen.add(key)
        rows.append(
            {
                **rec,
                "id": f"{source}:{uid}",
                "wav": key,
                "text": text,
                "source": source,
                "split": "dev" if split == "dev" else "train",
                "kind": f"h3_{source}_{split}",
                "evaluation_only": split == "dev",
                "do_not_train": split == "dev",
                "training_use": split == "train",
            }
        )
    if not rows:
        raise SystemExit(f"empty {source} {split} manifest: {path}")
    return rows


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    if len(rows) < n:
        raise SystemExit(f"requested {n} rows but only {len(rows)} available")
    picked = list(rows)
    random.Random(seed).shuffle(picked)
    return picked[:n]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aishell-train", required=True)
    ap.add_argument("--cv-train", required=True)
    ap.add_argument("--alimeeting-train", required=True)
    ap.add_argument("--aishell-dev", required=True)
    ap.add_argument("--cv-dev", required=True)
    ap.add_argument("--alimeeting-dev", required=True)
    ap.add_argument("--out-dir", default="data/h3")
    ap.add_argument("--total-train", type=int, default=60000)
    ap.add_argument("--aishell-ratio", type=float, default=0.35)
    ap.add_argument("--cv-ratio", type=float, default=0.40)
    ap.add_argument("--alimeeting-ratio", type=float, default=0.25)
    ap.add_argument("--dev-per-source", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260911)
    args = ap.parse_args()

    ratios = {
        "aishell": args.aishell_ratio,
        "common_voice_26_zhcn": args.cv_ratio,
        "alimeeting": args.alimeeting_ratio,
    }
    if args.total_train <= 0 or any(v <= 0 for v in ratios.values()):
        raise SystemExit("total and all ratios must be positive")
    if abs(sum(ratios.values()) - 1.0) > 1e-8:
        raise SystemExit(f"ratios must sum to 1.0, got {sum(ratios.values())}")

    train_inputs = {
        "aishell": Path(args.aishell_train),
        "common_voice_26_zhcn": Path(args.cv_train),
        "alimeeting": Path(args.alimeeting_train),
    }
    dev_inputs = {
        "aishell": Path(args.aishell_dev),
        "common_voice_26_zhcn": Path(args.cv_dev),
        "alimeeting": Path(args.alimeeting_dev),
    }
    train = []
    requested = {}
    for i, (source, path) in enumerate(train_inputs.items()):
        rows = read_checked(path, "train", source)
        n = round(args.total_train * ratios[source])
        requested[source] = n
        train.extend(sample(rows, n, args.seed + i))
    if len(train) != args.total_train:
        # Put any rounding remainder into AISHELL replay.
        delta = args.total_train - len(train)
        if delta:
            current = [r for r in train if r["source"] == "aishell"]
            rows = read_checked(train_inputs["aishell"], "train", "aishell")
            used = {r["wav"] for r in current}
            extra = [r for r in rows if r["wav"] not in used]
            train.extend(sample(extra, delta, args.seed + 10))
            requested["aishell"] += delta

    dev = []
    for i, (source, path) in enumerate(dev_inputs.items()):
        rows = read_checked(path, "dev", source)
        dev.extend(sample(rows, min(args.dev_per_source, len(rows)), args.seed + 20 + i))
    random.Random(args.seed + 30).shuffle(train)
    random.Random(args.seed + 31).shuffle(dev)
    train_wavs = {r["wav"] for r in train}
    overlap = train_wavs.intersection(r["wav"] for r in dev)
    if overlap:
        raise SystemExit(f"train/dev audio overlap: {next(iter(overlap))}")

    out_dir = Path(args.out_dir)
    train_out = out_dir / "h3a_train_ali25_cv40_aishell35.jsonl"
    dev_out = out_dir / "h3a_dev_ali_cv_aishell.jsonl"
    write(train_out, train)
    write(dev_out, dev)
    summary = {
        "kind": "h3a_public_cross_domain_manifests",
        "seed": args.seed,
        "speed_perturbation": False,
        "train": {
            "path": str(train_out), "n": len(train), "sha256": sha256(train_out),
            "by_source": dict(Counter(r["source"] for r in train)),
        },
        "dev": {
            "path": str(dev_out), "n": len(dev), "sha256": sha256(dev_out),
            "by_source": dict(Counter(r["source"] for r in dev)),
        },
        "requested_train_by_source": requested,
        "test_rows": 0,
        "evaluation_only_in_train": 0,
    }
    (out_dir / "h3a_manifests.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
