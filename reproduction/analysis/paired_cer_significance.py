#!/usr/bin/env python3
"""Paired inference for two ASR JSONL outputs using corpus-level CER.

Each JSONL must contain one row per utterance with these fields:
  id, text (or text_gold/gold/ref), hyp

The script checks exact ID/reference alignment, computes the observed corpus CER
difference, a paired percentile-bootstrap confidence interval, and paired
randomization p-values obtained by swapping system outputs within utterances.

By convention, system A should be the proposed/better system and system B the
comparison system. A negative ``delta_cer`` means that A has lower CER.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reproduction.evaluation.asr_official_eval import norm


def edit_distance(reference: str, hypothesis: str) -> int:
    ref = list(norm(reference))
    hyp = list(norm(hypothesis))
    previous = list(range(len(hyp) + 1))
    for i, ref_char in enumerate(ref, 1):
        current = [i]
        for j, hyp_char in enumerate(hyp, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (ref_char != hyp_char),
                )
            )
        previous = current
    return previous[-1]


def reference_text(row: dict) -> str:
    for key in ("text", "text_gold", "gold", "ref", "reference"):
        value = row.get(key)
        if value is not None:
            return str(value)
    raise ValueError("row has no reference field: text/text_gold/gold/ref/reference")


def read_jsonl(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid = str(row.get("id") or "")
            if not uid:
                raise ValueError(f"{path}:{line_no}: missing id")
            if uid in rows:
                raise ValueError(f"{path}:{line_no}: duplicate id {uid}")
            if "hyp" not in row:
                raise ValueError(f"{path}:{line_no}: missing hyp")
            rows[uid] = row
    if not rows:
        raise ValueError(f"empty JSONL: {path}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", required=True, help="JSONL for system A (normally Full)")
    parser.add_argument("--b", required=True, help="JSONL for system B (normally noAli)")
    parser.add_argument("--name-a", default="system_a")
    parser.add_argument("--name-b", default="system_b")
    parser.add_argument("--bootstrap", type=int, default=20000)
    parser.add_argument("--permutations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260917)
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.bootstrap < 1000:
        raise SystemExit("--bootstrap must be at least 1000")
    if args.permutations < 1000:
        raise SystemExit("--permutations must be at least 1000")

    path_a, path_b = Path(args.a), Path(args.b)
    rows_a, rows_b = read_jsonl(path_a), read_jsonl(path_b)
    ids_a, ids_b = set(rows_a), set(rows_b)
    if ids_a != ids_b:
        raise SystemExit(
            "ID sets differ: "
            f"only_a={len(ids_a - ids_b)} only_b={len(ids_b - ids_a)}"
        )

    ids = sorted(ids_a)
    ref_lengths: list[int] = []
    errors_a: list[int] = []
    errors_b: list[int] = []
    for uid in ids:
        ref_a = reference_text(rows_a[uid])
        ref_b = reference_text(rows_b[uid])
        if norm(ref_a) != norm(ref_b):
            raise SystemExit(f"normalized references differ for id={uid}")
        normalized_ref = norm(ref_a)
        ref_lengths.append(len(normalized_ref))
        errors_a.append(edit_distance(ref_a, str(rows_a[uid]["hyp"])))
        errors_b.append(edit_distance(ref_a, str(rows_b[uid]["hyp"])))

    total_ref = sum(ref_lengths)
    if total_ref == 0:
        raise SystemExit("all normalized references are empty")
    cer_a = sum(errors_a) / total_ref
    cer_b = sum(errors_b) / total_ref
    observed = cer_a - cer_b

    rng = np.random.default_rng(args.seed)
    n = len(ids)
    ref_array = np.asarray(ref_lengths, dtype=np.int64)
    error_a_array = np.asarray(errors_a, dtype=np.int64)
    error_b_array = np.asarray(errors_b, dtype=np.int64)
    bootstrap_delta = np.empty(args.bootstrap, dtype=np.float64)
    bootstrap_batch = 256
    for start in range(0, args.bootstrap, bootstrap_batch):
        stop = min(start + bootstrap_batch, args.bootstrap)
        indices = rng.integers(0, n, size=(stop - start, n), dtype=np.int32)
        sampled_ref = ref_array[indices].sum(axis=1)
        sampled_a = error_a_array[indices].sum(axis=1) / sampled_ref
        sampled_b = error_b_array[indices].sum(axis=1) / sampled_ref
        bootstrap_delta[start:stop] = sampled_a - sampled_b
    ci_low, ci_high = np.quantile(bootstrap_delta, [0.025, 0.975]).tolist()

    # Paired randomization: under the null, each utterance's two outputs are
    # exchangeable. Swapping outputs is equivalent to randomly flipping the
    # sign of its error-count difference. The total reference length is fixed.
    paired_error_delta = error_a_array - error_b_array
    observed_abs = abs(observed)
    one_sided_extreme = 0
    two_sided_extreme = 0
    permutation_batch = 2048
    for start in range(0, args.permutations, permutation_batch):
        stop = min(start + permutation_batch, args.permutations)
        signs = rng.integers(
            0, 2, size=(stop - start, n), dtype=np.int8
        ) * 2 - 1
        permuted_delta = (signs @ paired_error_delta) / total_ref
        one_sided_extreme += int(np.count_nonzero(permuted_delta <= observed))
        two_sided_extreme += int(np.count_nonzero(np.abs(permuted_delta) >= observed_abs))
    p_one_sided = (one_sided_extreme + 1) / (args.permutations + 1)
    p_two_sided = (two_sided_extreme + 1) / (args.permutations + 1)

    wins_a = sum(a < b for a, b in zip(errors_a, errors_b))
    ties = sum(a == b for a, b in zip(errors_a, errors_b))
    wins_b = n - wins_a - ties
    result = {
        "system_a": args.name_a,
        "system_b": args.name_b,
        "file_a": str(path_a),
        "file_b": str(path_b),
        "n_pairs": n,
        "total_reference_characters": total_ref,
        "corpus_cer_a": cer_a,
        "corpus_cer_b": cer_b,
        "delta_cer_a_minus_b": observed,
        "absolute_reduction_b_minus_a": cer_b - cer_a,
        "relative_reduction_vs_b": (cer_b - cer_a) / cer_b if cer_b else None,
        "paired_bootstrap": {
            "repeats": args.bootstrap,
            "ci95_delta_a_minus_b": [ci_low, ci_high],
            "ci95_absolute_reduction_b_minus_a": [-ci_high, -ci_low],
            "resampling_unit": "utterance",
        },
        "paired_randomization": {
            "permutations": args.permutations,
            "p_one_sided_a_lower_than_b": p_one_sided,
            "p_two_sided": p_two_sided,
            "null": "within-utterance exchangeability of the two system outputs",
        },
        "utterance_error_wins": {
            f"{args.name_a}_lower_error": wins_a,
            "tie": ties,
            f"{args.name_b}_lower_error": wins_b,
        },
        "seed": args.seed,
        "normalizer": "asr_official_eval.norm",
    }

    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    print(
        "\nPaper-ready: "
        f"{args.name_a} CER={cer_a * 100:.3f}%, "
        f"{args.name_b} CER={cer_b * 100:.3f}%, "
        f"delta={observed * 100:.3f} percentage points, "
        f"95% CI [{ci_low * 100:.3f}, {ci_high * 100:.3f}], "
        f"paired randomization p(two-sided)={p_two_sided:.6g}."
    )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
