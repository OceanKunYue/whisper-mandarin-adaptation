#!/usr/bin/env python3
"""Compare full and noAli stage-2 LoRA increments from the same H2-A adapter."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from reproduction.analysis.analyze_lora_subspaces import (
    adapter_weights,
    compact_svd,
    matrix_cosine,
    module_pairs,
    principal_stats,
    scaling,
    spectrum_stats,
)


def increment_svd(
    base_pair: tuple[torch.Tensor, torch.Tensor],
    target_pair: tuple[torch.Tensor, torch.Tensor],
    base_scale: float,
    target_scale: float,
):
    a0, b0 = base_pair
    at, bt = target_pair
    left = torch.cat((bt * target_scale, -b0 * base_scale), dim=1)
    right = torch.cat((at, a0), dim=0)
    return compact_svd(left, right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", required=True, help="H2-A adapter directory")
    parser.add_argument("--full", required=True, help="H3-A-H2A adapter directory")
    parser.add_argument("--noali", required=True, help="H3-A-noAli adapter directory")
    parser.add_argument("--out", default="results/h3a_full_vs_noali_subspaces")
    args = parser.parse_args()

    paths = {key: Path(getattr(args, key)) for key in ("stage1", "full", "noali")}
    loaded = {key: adapter_weights(path) for key, path in paths.items()}
    pairs = {key: module_pairs(item[0]) for key, item in loaded.items()}
    configs = {key: item[1] for key, item in loaded.items()}
    module_sets = {key: set(value) for key, value in pairs.items()}
    if len({frozenset(value) for value in module_sets.values()}) != 1:
        raise SystemExit(
            "adapter module mismatch: "
            + ", ".join(f"{key}={len(value)}" for key, value in module_sets.items())
        )

    rows = []
    for name in sorted(module_sets["stage1"]):
        shapes = {
            key: (tuple(value[name][0].shape), tuple(value[name][1].shape))
            for key, value in pairs.items()
        }
        if len(set(shapes.values())) != 1:
            raise SystemExit(f"shape mismatch for {name}: {shapes}")

        scales = {
            key: scaling(configs[key], name, pairs[key][name][0].shape[0])
            for key in pairs
        }
        uf, sf, vhf = increment_svd(
            pairs["stage1"][name], pairs["full"][name], scales["stage1"], scales["full"]
        )
        un, sn, vhn = increment_svd(
            pairs["stage1"][name], pairs["noali"][name], scales["stage1"], scales["noali"]
        )
        stats_f, stats_n = spectrum_stats(sf), spectrum_stats(sn)
        kf, kn = int(stats_f["rank95"]), int(stats_n["rank95"])
        left = principal_stats(uf[:, :kf], un[:, :kn])
        right = principal_stats(vhf[:kf].T, vhn[:kn].T)
        norm_f = float(torch.linalg.vector_norm(sf))
        norm_n = float(torch.linalg.vector_norm(sn))
        rows.append({
            "module": name,
            "full_increment_frobenius": norm_f,
            "noali_increment_frobenius": norm_n,
            "full_to_noali_norm_ratio": norm_f / norm_n if norm_n else None,
            "increment_cosine": matrix_cosine(uf, sf, vhf, un, sn, vhn),
            "left_mean_cos2": left["mean_cos2"],
            "right_mean_cos2": right["mean_cos2"],
            "full_effective_rank": stats_f["effective_rank"],
            "noali_effective_rank": stats_n["effective_rank"],
            "full_rank95": stats_f["rank95"],
            "noali_rank95": stats_n["rank95"],
        })

    joint_energy = torch.tensor([
        row["full_increment_frobenius"] ** 2 + row["noali_increment_frobenius"] ** 2
        for row in rows
    ])
    joint_weight = joint_energy / joint_energy.sum().clamp_min(1e-30)

    def weighted(field: str) -> float:
        return float(sum(float(w) * float(row[field]) for w, row in zip(joint_weight, rows)))

    full_total = math.sqrt(sum(row["full_increment_frobenius"] ** 2 for row in rows))
    noali_total = math.sqrt(sum(row["noali_increment_frobenius"] ** 2 for row in rows))
    summary = {
        "stage1_adapter": str(paths["stage1"]),
        "full_adapter": str(paths["full"]),
        "noali_adapter": str(paths["noali"]),
        "interpretation": {
            "full_increment": "effective H3-A-H2A update minus effective H2-A update",
            "noali_increment": "effective H3-A-noAli update minus effective H2-A update",
        },
        "n_modules": len(rows),
        "full_increment_total_frobenius": full_total,
        "noali_increment_total_frobenius": noali_total,
        "full_to_noali_total_norm_ratio": full_total / noali_total if noali_total else None,
        "joint_energy_weighted_increment_cosine": weighted("increment_cosine"),
        "joint_energy_weighted_left_mean_cos2": weighted("left_mean_cos2"),
        "joint_energy_weighted_right_mean_cos2": weighted("right_mean_cos2"),
        "joint_energy_weighted_full_effective_rank": weighted("full_effective_rank"),
        "joint_energy_weighted_noali_effective_rank": weighted("noali_effective_rank"),
        "causal_limit": (
            "This is a descriptive comparison between independently optimized trajectories; "
            "full minus noAli must not be interpreted as a causal AliMeeting-only update."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "layers": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
