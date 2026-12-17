#!/usr/bin/env python3
"""Compare stage-1 LoRA updates with the incremental stage-2 update.

For each adapted linear layer, this script analyzes

    W_stage1 = scale_1 * B_1 @ A_1
    W_stage2_increment = scale_2 * B_2 @ A_2 - W_stage1

without materializing the full dense matrices. It reports singular-value
energy, effective rank, Frobenius norms, directional cosine, and principal
angle similarities between the left/output and right/input subspaces.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file


def adapter_weights(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    config_path = path / "adapter_config.json"
    weights_path = path / "adapter_model.safetensors"
    if not config_path.is_file() or not weights_path.is_file():
        raise SystemExit(f"invalid adapter directory: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = {key: value.float().cpu() for key, value in load_file(str(weights_path)).items()}
    return weights, config


def module_pairs(weights: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in weights.items():
        if ".lora_A." in key:
            name = key.split(".lora_A.", 1)[0]
            pairs.setdefault(name, {})["A"] = value
        elif ".lora_B." in key:
            name = key.split(".lora_B.", 1)[0]
            pairs.setdefault(name, {})["B"] = value
    bad = [name for name, item in pairs.items() if set(item) != {"A", "B"}]
    if bad:
        raise SystemExit(f"incomplete LoRA tensors: {bad[:3]}")
    return {name: (item["A"], item["B"]) for name, item in pairs.items()}


def scaling(config: dict, module_name: str, rank: int) -> float:
    rank_pattern = config.get("rank_pattern") or {}
    alpha_pattern = config.get("alpha_pattern") or {}
    short = module_name.removeprefix("base_model.model.")
    matched_rank = next((value for key, value in rank_pattern.items() if short.endswith(key)), rank)
    alpha = next(
        (value for key, value in alpha_pattern.items() if short.endswith(key)),
        config.get("lora_alpha", matched_rank),
    )
    denominator = math.sqrt(matched_rank) if config.get("use_rslora", False) else matched_rank
    return float(alpha) / float(denominator)


def compact_svd(left: torch.Tensor, right: torch.Tensor, eps: float = 1e-10):
    """SVD of left @ right using QR and a small core matrix."""
    q_left, r_left = torch.linalg.qr(left, mode="reduced")
    q_right, r_right = torch.linalg.qr(right.T, mode="reduced")
    u_core, singular, vh_core = torch.linalg.svd(r_left @ r_right.T, full_matrices=False)
    keep = singular > max(float(singular.max()) * eps, eps) if singular.numel() else singular.bool()
    return q_left @ u_core[:, keep], singular[keep], vh_core[keep] @ q_right.T


def spectrum_stats(singular: torch.Tensor) -> dict[str, float | int | list[float]]:
    energy = singular.square()
    total = float(energy.sum())
    if not total:
        return {"rank": 0, "effective_rank": 0.0, "rank90": 0, "rank95": 0, "rank99": 0,
                "top5_energy": 0.0, "singular_values": []}
    probability = energy / energy.sum()
    cumulative = probability.cumsum(0)
    def energy_rank(level: float) -> int:
        return int(torch.searchsorted(cumulative, torch.tensor(level)).item()) + 1
    entropy = float(-(probability * probability.clamp_min(1e-30).log()).sum())
    return {
        "rank": int(singular.numel()),
        "effective_rank": math.exp(entropy),
        "rank90": energy_rank(0.90),
        "rank95": energy_rank(0.95),
        "rank99": energy_rank(0.99),
        "top5_energy": float(probability[:5].sum()),
        "singular_values": [float(value) for value in singular],
    }


def principal_stats(basis_1: torch.Tensor, basis_2: torch.Tensor) -> dict[str, float]:
    if basis_1.numel() == 0 or basis_2.numel() == 0:
        return {"mean_cos2": 0.0, "min_cos": 0.0, "max_cos": 0.0}
    cosines = torch.linalg.svdvals(basis_1.T @ basis_2).clamp(0, 1)
    return {
        "mean_cos2": float(cosines.square().mean()),
        "min_cos": float(cosines.min()),
        "max_cos": float(cosines.max()),
    }


def matrix_cosine(u1, s1, vh1, u2, s2, vh2) -> float:
    cross_u = u1.T @ u2
    cross_v = vh1 @ vh2.T
    inner = ((s1[:, None] * s2[None, :]) * cross_u * cross_v).sum()
    denom = torch.linalg.vector_norm(s1) * torch.linalg.vector_norm(s2)
    return float(inner / denom) if float(denom) else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", required=True, help="H2-A adapter directory")
    parser.add_argument("--stage2", required=True, help="H3-A-H2A cumulative adapter directory")
    parser.add_argument("--out", default="results/lora_subspace_analysis")
    args = parser.parse_args()

    stage1_path, stage2_path = Path(args.stage1), Path(args.stage2)
    weights1, config1 = adapter_weights(stage1_path)
    weights2, config2 = adapter_weights(stage2_path)
    pairs1, pairs2 = module_pairs(weights1), module_pairs(weights2)
    if set(pairs1) != set(pairs2):
        only1, only2 = sorted(set(pairs1) - set(pairs2)), sorted(set(pairs2) - set(pairs1))
        raise SystemExit(f"adapter module mismatch: stage1_only={only1[:3]} stage2_only={only2[:3]}")

    rows = []
    for name in sorted(pairs1):
        a1, b1 = pairs1[name]
        a2, b2 = pairs2[name]
        if a1.shape != a2.shape or b1.shape != b2.shape:
            raise SystemExit(f"shape mismatch for {name}: {a1.shape}/{b1.shape} vs {a2.shape}/{b2.shape}")
        scale1 = scaling(config1, name, a1.shape[0])
        scale2 = scaling(config2, name, a2.shape[0])

        # Low-rank factorizations of W1 and W2-W1.
        left1, right1 = b1 * scale1, a1
        left_inc = torch.cat((b2 * scale2, -b1 * scale1), dim=1)
        right_inc = torch.cat((a2, a1), dim=0)
        u1, s1, vh1 = compact_svd(left1, right1)
        ui, si, vhi = compact_svd(left_inc, right_inc)
        stats1, statsi = spectrum_stats(s1), spectrum_stats(si)
        k1, ki = int(stats1["rank95"]), int(statsi["rank95"])
        left_overlap = principal_stats(u1[:, :k1], ui[:, :ki])
        right_overlap = principal_stats(vh1[:k1].T, vhi[:ki].T)
        norm1, normi = float(torch.linalg.vector_norm(s1)), float(torch.linalg.vector_norm(si))
        rows.append({
            "module": name,
            "out_features": int(b1.shape[0]),
            "in_features": int(a1.shape[1]),
            "lora_rank": int(a1.shape[0]),
            "stage1_scale": scale1,
            "stage2_scale": scale2,
            "stage1_frobenius": norm1,
            "stage2_increment_frobenius": normi,
            "increment_to_stage1_norm": normi / norm1 if norm1 else None,
            "update_cosine": matrix_cosine(u1, s1, vh1, ui, si, vhi),
            "left_mean_cos2": left_overlap["mean_cos2"],
            "left_min_cos": left_overlap["min_cos"],
            "left_max_cos": left_overlap["max_cos"],
            "right_mean_cos2": right_overlap["mean_cos2"],
            "right_min_cos": right_overlap["min_cos"],
            "right_max_cos": right_overlap["max_cos"],
            **{f"stage1_{key}": value for key, value in stats1.items() if key != "singular_values"},
            **{f"increment_{key}": value for key, value in statsi.items() if key != "singular_values"},
            "stage1_singular_values": stats1["singular_values"],
            "increment_singular_values": statsi["singular_values"],
        })

    weights = torch.tensor([row["stage2_increment_frobenius"] ** 2 for row in rows])
    weights = weights / weights.sum().clamp_min(1e-30)
    def weighted(field: str) -> float:
        return float(sum(float(weight) * float(row[field]) for weight, row in zip(weights, rows)))
    total_stage1 = math.sqrt(sum(row["stage1_frobenius"] ** 2 for row in rows))
    total_increment = math.sqrt(sum(row["stage2_increment_frobenius"] ** 2 for row in rows))
    summary = {
        "stage1_adapter": str(stage1_path),
        "stage2_adapter": str(stage2_path),
        "interpretation": "stage2_increment = effective cumulative H3 update - effective H2 update",
        "n_modules": len(rows),
        "stage1_total_frobenius": total_stage1,
        "stage2_increment_total_frobenius": total_increment,
        "increment_to_stage1_total_norm": total_increment / total_stage1 if total_stage1 else None,
        "increment_energy_weighted_update_cosine": weighted("update_cosine"),
        "increment_energy_weighted_left_mean_cos2": weighted("left_mean_cos2"),
        "increment_energy_weighted_right_mean_cos2": weighted("right_mean_cos2"),
        "increment_energy_weighted_stage1_effective_rank": weighted("stage1_effective_rank"),
        "increment_energy_weighted_increment_effective_rank": weighted("increment_effective_rank"),
        "notes": {
            "mean_cos2": "0 indicates orthogonal subspaces; 1 indicates complete overlap for the compared 95%-energy bases",
            "update_cosine": "signed Frobenius cosine between the stage-1 update and stage-2 incremental update",
            "causal_limit": "subspace separation is descriptive evidence, not proof of acoustic-linguistic disentanglement",
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "layers": rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    csv_rows = [{key: value for key, value in row.items() if not isinstance(value, list)} for row in rows]
    with out.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
