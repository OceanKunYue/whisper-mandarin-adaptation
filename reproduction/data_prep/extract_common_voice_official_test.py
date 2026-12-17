#!/usr/bin/env python3
"""Extract official Common Voice zh-CN **test** clips from the 26.0 tar.gz.

Does not unpack the full 21GB archive. Writes eval-only jsonl.
Do not train on this split.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from reproduction.evaluation.eval_data_utils import eval_only_fields
from reproduction.data_prep.extract_common_voice_sample import (
    DEFAULT_TAR,
    archive_clip_name,
    extract_clips,
    find_and_extract_tsvs,
    iter_members,  # noqa: F401
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--tar",
        default=str(Path.home() / "Downloads" / "1781720596451-cv-corpus-26.0-2026-06-12-zh-CN.tar.gz"),
    )
    ap.add_argument("--out", default="data/eval_common_voice_zhcn_test")
    args = ap.parse_args()

    tar_path = Path(args.tar)
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    if not tar_path.is_file():
        raise SystemExit(f"missing tar: {tar_path}")

    print(f"tar={tar_path} out={dest}", flush=True)
    tsvs = find_and_extract_tsvs(tar_path, dest)
    test_tsv = tsvs.get("test.tsv")
    if test_tsv is None or not test_tsv.is_file():
        raise SystemExit("test.tsv not in archive header; cannot extract official test")

    rows = []
    with test_tsv.open(encoding="utf-8") as handle:
        for raw in csv.DictReader(handle, delimiter="\t"):
            sentence = (raw.get("sentence") or "").strip()
            path = (raw.get("path") or "").strip()
            if not sentence or not path:
                continue
            rows.append(
                {
                    "path": path,
                    "sentence": sentence,
                    "client_id": (raw.get("client_id") or "").strip(),
                    "locale": (raw.get("locale") or "zh-CN").strip(),
                }
            )
    wanted = {archive_clip_name(test_tsv, dest, row["path"]) for row in rows}
    print(f"official test rows={len(rows)} clips={len(wanted)}", flush=True)
    found = extract_clips(tar_path, dest, wanted)

    jobs = []
    missing = 0
    for row in rows:
        rel = archive_clip_name(test_tsv, dest, row["path"])
        wav = dest / rel
        if not wav.is_file():
            missing += 1
            continue
        jobs.append(
            {
                "id": Path(row["path"]).stem,
                "wav": str(wav.resolve()),
                "text": row["sentence"],
                "text_gold": row["sentence"],
                "split": "test",
                "kind": "common_voice_zhcn_test_eval",
                "source": "common_voice_26.0_zh-CN_test",
                "speaker_id": row["client_id"],
                **eval_only_fields(),
            }
        )
    jsonl = dest / "common_voice_zhcn_test.jsonl"
    with jsonl.open("w", encoding="utf-8") as handle:
        for rec in jobs:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "tar": str(tar_path),
        "n_test_tsv": len(rows),
        "n_extracted": found,
        "n_jsonl": len(jobs),
        "n_missing": missing,
        "jsonl": str(jsonl),
        "do_not_train": True,
        "note": "official Common Voice zh-CN test only; Mandarin sentences as shipped",
    }
    (dest / "common_voice_zhcn_test.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if missing:
        raise SystemExit(f"missing {missing} official test clips")


if __name__ == "__main__":
    main()
