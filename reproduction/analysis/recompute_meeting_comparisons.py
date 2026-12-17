"""Recompute the paper's paired Meeting CER intervals from released edit counts."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows, index, groups, error_columns):
    seen = set()
    totals = np.zeros((1 + len(error_columns), len(groups)), dtype=np.int64)
    for row in rows:
        uid = row["id"]
        if uid in seen or uid not in index:
            raise ValueError(f"Duplicate or unmapped utterance: {uid}")
        seen.add(uid)
        totals[:, index[uid]] += [int(row[key]) for key in ("reference_characters", *error_columns)]
    if seen != index.keys() or totals[0].sum() != 220385 or np.any(totals[0] <= 0):
        raise ValueError("Reference coverage differs from the paper's Meeting test")
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--replicates", type=int, default=20000)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("--replicates must be positive")
    mapping = read_csv(args.artifacts / "meeting_groups.csv")
    groups = sorted({row["meeting_id"] for row in mapping})
    positions = {group: j for j, group in enumerate(groups)}
    index = {row["id"]: positions[row["meeting_id"]] for row in mapping}
    if len(groups) != 197 or len(index) != len(mapping) or len(index) != 8370:
        raise ValueError("Expected 8,370 distinct utterances in 197 groups")
    fixed = read_csv(args.artifacts / "fixed800_utterance_edit_counts.csv")
    ref, full800, general800 = aggregate(fixed, index, groups, ("full_errors", "general_only_errors"))
    runs = {}
    for row in read_csv(args.artifacts / "single_stage_meeting_edit_counts.csv"):
        runs.setdefault(row["run"], []).append(row)
    errors = {}
    for name, rows in runs.items():
        lengths, errors[name] = aggregate(rows, index, groups, ("errors",))
        if not np.array_equal(lengths, ref):
            raise ValueError(f"Reference lengths by meeting differ for {name}")
    if not np.array_equal(full800, errors["full11"]):
        raise ValueError("Full seed 11 counts differ from the fixed-800 comparator")
    draws = np.random.Generator(np.random.PCG64(args.seed)).integers(
        len(groups), size=(args.replicates, len(groups))
    )
    denominators = ref[draws].sum(axis=1)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("comparison", "A_CER_percent", "B_CER_percent", "delta_pp", "CI_low_pp", "CI_high_pp"))

    def report(label, a, b):
        delta = a - b
        samples = 100 * delta[draws].sum(axis=1) / denominators
        lo, hi = np.percentile(samples, (2.5, 97.5), method="linear")
        values = (100 * a.sum() / ref.sum(), 100 * b.sum() / ref.sum(),
                  100 * delta.sum() / ref.sum(), lo, hi)
        writer.writerow((label, *(format(value, ".6f") for value in values)))

    report("Full minus w/o Target at Stage 2 update 800", full800, general800)
    report("A1-E minus Full", errors["a1e"], errors["full11"])
    seeds = ("11", "21", "31")
    for seed in seeds:
        report(f"A1-T minus Full, seed 202609{seed}", errors[f"a1t{seed}"], errors[f"full{seed}"])
    report("A1-T minus Full, mean over seed pairs",
           np.mean([errors[f"a1t{seed}"] for seed in seeds], axis=0),
           np.mean([errors[f"full{seed}"] for seed in seeds], axis=0))


if __name__ == "__main__":
    main()
