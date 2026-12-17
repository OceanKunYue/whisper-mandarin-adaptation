#!/usr/bin/env python3
"""Summarize per-module LoRA subspace results by stack, depth and projection."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


FIELDS = (
    "update_cosine",
    "left_mean_cos2",
    "right_mean_cos2",
    "increment_to_stage1_norm",
    "stage1_effective_rank",
    "increment_effective_rank",
)


def classify(module: str) -> dict[str, str | int]:
    stack_match = re.search(r"\.(encoder|decoder)\.layers\.(\d+)\.", module)
    if not stack_match:
        raise ValueError(f"cannot parse stack/layer: {module}")
    stack, layer_text = stack_match.groups()
    layer = int(layer_text)
    projection = module.rsplit(".", 1)[-1]
    if ".encoder_attn." in module:
        block = "cross_attention"
    elif ".self_attn." in module:
        block = "self_attention"
    elif projection in {"fc1", "fc2"}:
        block = "feed_forward"
    else:
        block = "other"
    return {"stack": stack, "layer": layer, "block": block, "projection": projection}


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    if not values:
        return float("nan")
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return values[low]
    return values[low] * (high - position) + values[high] * (position - low)


def summarize(rows: list[dict]) -> dict:
    energy = [float(row["stage2_increment_frobenius"]) ** 2 for row in rows]
    total_energy = sum(energy)
    result = {"n_modules": len(rows), "increment_energy": total_energy}
    for field in FIELDS:
        values = [float(row[field]) for row in rows if row.get(field) not in {None, "", "None"}]
        paired_energy = [e for e, row in zip(energy, rows) if row.get(field) not in {None, "", "None"}]
        denom = sum(paired_energy)
        result[field] = {
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "q25": quantile(values, 0.25),
            "q75": quantile(values, 0.75),
            "energy_weighted_mean": sum(e * v for e, v in zip(paired_energy, values)) / denom if denom else 0.0,
        }
    cosine = [float(row["update_cosine"]) for row in rows]
    result["update_cosine_sign_fraction"] = {
        "negative": sum(value < -0.05 for value in cosine) / len(cosine),
        "near_zero": sum(abs(value) <= 0.05 for value in cosine) / len(cosine),
        "positive": sum(value > 0.05 for value in cosine) / len(cosine),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, help="CSV from analyze_lora_subspaces.py")
    parser.add_argument("--out", default="results/h2a_h3a_lora_subspace_grouped.json")
    args = parser.parse_args()

    with Path(args.csv).open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(classify(row["module"]))
    max_layer = {
        stack: max(int(row["layer"]) for row in rows if row["stack"] == stack)
        for stack in {str(row["stack"]) for row in rows}
    }
    for row in rows:
        denominator = max(1, max_layer[str(row["stack"])])
        relative = int(row["layer"]) / denominator
        row["depth"] = "early" if relative < 1 / 3 else "middle" if relative < 2 / 3 else "late"

    groups: dict[str, dict[str, list[dict]]] = {}
    for key in ("stack", "depth", "block", "projection"):
        bucket: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            bucket[str(row[key])].append(row)
        groups[key] = dict(bucket)
    stack_depth: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        stack_depth[f"{row['stack']}:{row['depth']}"].append(row)
    groups["stack_depth"] = dict(stack_depth)

    energies = sorted(
        ((float(row["stage2_increment_frobenius"]) ** 2, row["module"]) for row in rows),
        reverse=True,
    )
    top_n = max(1, math.ceil(len(rows) * 0.10))
    total = sum(value for value, _ in energies)
    output = {
        "overall": summarize(rows),
        "energy_concentration": {
            "top_10_percent_module_count": top_n,
            "top_10_percent_energy_fraction": sum(value for value, _ in energies[:top_n]) / total,
            "top_10_modules": [
                {"module": module, "energy_fraction": value / total}
                for value, module in energies[:10]
            ],
        },
        "groups": {
            dimension: {name: summarize(group_rows) for name, group_rows in sorted(bucket.items())}
            for dimension, bucket in groups.items()
        },
        "interpretation_guard": (
            "Layerwise subspace differences are descriptive parameter-space evidence. "
            "They do not identify acoustic or linguistic representations without activation-level analysis."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "n_modules": len(rows),
        "top_10_percent_energy_fraction": output["energy_concentration"]["top_10_percent_energy_fraction"],
        "by_stack": output["groups"]["stack"],
        "by_block": output["groups"]["block"],
    }, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
