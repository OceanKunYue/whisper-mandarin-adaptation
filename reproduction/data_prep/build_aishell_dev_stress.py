#!/usr/bin/env python3
"""Build paired low-volume and DNS-noisy AISHELL dev evaluation audio.

Eval-only. 300 source utterances x 6 conditions = 1800 clips. Freeze the
manifest after the first successful build; do not rebuild with a new seed.
Never add this jsonl to a training mix.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from reproduction.evaluation.eval_data_utils import (
    SR,
    eval_only_fields,
    load_audio,
    mix_snr,
    noise_crop_start,
    read_jsonl,
    require_new_manifest,
    rms,
    seconds,
    validate_asr_rows,
    validate_dns_dev,
    write_jsonl,
    write_summary,
    write_wav,
)

FORCED_IDS = ("BAC009S0739W0214",)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speech", default="data/eval_aishell_dev_ns.jsonl")
    ap.add_argument("--dns-dev", default="data/dns_cc0_no_speech/dns_cc0_dev.accepted.jsonl")
    ap.add_argument("--out-root", default="data/eval_aishell_dev_stress")
    ap.add_argument("--n-source", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20260829)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.n_source <= 0:
        raise SystemExit("--n-source must be positive")
    speech_path = Path(args.speech)
    dns_path = Path(args.dns_dev)
    out_root = Path(args.out_root)
    manifest = out_root / "aishell_dev_stress.jsonl"
    require_new_manifest(manifest, args.overwrite)
    speech_rows = validate_asr_rows(read_jsonl(speech_path))
    dns_rows = validate_dns_dev(read_jsonl(dns_path))
    if len(speech_rows) < args.n_source:
        raise SystemExit(f"need {args.n_source} speech rows, found {len(speech_rows)}")

    by_id = {row["id"]: row for row in speech_rows}
    selected = [by_id[uid] for uid in FORCED_IDS if uid in by_id]
    forced = {row["id"] for row in selected}
    candidates = [row for row in speech_rows if row["id"] not in forced]
    rng = np.random.default_rng(args.seed)
    choice = rng.choice(len(candidates), size=args.n_source - len(selected), replace=False)
    selected.extend(candidates[int(index)] for index in choice)

    conditions = (
        ("clean", None, None),
        ("gain_0p1", 0.1, None),
        ("gain_0p03", 0.03, None),
        ("dns_snr12", None, 12.0),
        ("dns_snr5", None, 5.0),
        ("dns_snr0", None, 0.0),
    )
    output = []
    for source_index, row in enumerate(selected):
        speech = load_audio(Path(row["wav"]))
        noise_row = dns_rows[source_index % len(dns_rows)]
        noise = load_audio(Path(noise_row["wav"]))
        noise_start = noise_crop_start(noise, len(speech), rng)
        for condition, gain, snr_db in conditions:
            used_noise = None
            if condition == "clean":
                wav = Path(row["wav"])
                output_audio = speech
            elif gain is not None:
                output_audio = (speech * gain).astype(np.float32)
                wav = out_root / "wavs" / condition / f"{row['id']}.wav"
                write_wav(wav, output_audio)
            else:
                used_noise = noise_row
                output_audio = mix_snr(speech, noise, float(snr_db), rng, start=noise_start)
                wav = out_root / "wavs" / condition / f"{row['id']}.wav"
                write_wav(wav, output_audio)
            output.append(
                {
                    "id": f"{row['id']}__{condition}",
                    "source_id": row["id"],
                    "wav": str(wav.resolve()),
                    "text": row["text"],
                    "kind": "asr_stress",
                    "bucket": condition,
                    "condition": condition,
                    "split": "dev_derived",
                    "gain": gain,
                    "snr_db": snr_db,
                    "noise_id": used_noise["id"] if used_noise else None,
                    "noise_start": noise_start if used_noise else None,
                    "source_rms": rms(speech),
                    "output_rms": rms(output_audio),
                    "duration": round(seconds(output_audio), 3),
                    "forced_short_outlier": row["id"] in FORCED_IDS,
                    "paired_snr_noise": True,
                    **eval_only_fields(),
                }
            )

    write_jsonl(manifest, output)
    summary = {
        "n": len(output),
        "n_source": len(selected),
        "out": str(manifest),
        "speech_source": str(speech_path),
        "noise_source": str(dns_path),
        "conditions": [item[0] for item in conditions],
        "by_condition": dict(Counter(row["condition"] for row in output)),
        "seed": args.seed,
        "sample_rate": SR,
        "paired_conditions": True,
        "paired_snr_same_noise_and_crop": True,
        "forced_ids": [uid for uid in FORCED_IDS if uid in by_id],
        "training_use": False,
        "expected_checks": ["p_nospeech_false_reject", "cer", "exact", "condition_delta"],
    }
    write_summary(out_root / "aishell_dev_stress.summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
