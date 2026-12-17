#!/usr/bin/env python3
"""Compare H2-A/H3-A encoder representations on clean and meeting speech.

The two adapters are evaluated on exactly the same utterances within each
condition. Hidden states are masked-mean pooled over valid encoder frames, then
compared layer by layer with linear CKA and paired-vector cosine similarity.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def read_jobs(
    path: Path, limit: int, seed: int, condition: str = "", source: str = ""
) -> list[dict]:
    rows = []
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        if condition and str(row.get("condition") or row.get("group") or "") != condition:
            continue
        if source and str(row.get("source") or "") != source:
            continue
        wav = Path(str(row.get("wav") or ""))
        uid = str(row.get("id") or wav.stem)
        if uid and wav.is_file():
            rows.append({"id": uid, "wav": str(wav.resolve())})
    if not rows:
        raise SystemExit(f"no usable audio in {path}")
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit > 0 else rows


def load_model(base: str, adapter: str, device: str):
    from peft import PeftModel
    from transformers import WhisperForConditionalGeneration

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = WhisperForConditionalGeneration.from_pretrained(base, dtype=dtype)
    model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    return model


def masked_mean(hidden: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
    mask = F.interpolate(
        feature_mask[:, None, :].float(), size=hidden.shape[1], mode="nearest"
    ).squeeze(1)
    mask = mask.to(hidden.device, hidden.dtype)
    return (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


def collect(
    base: str,
    adapter: str,
    jobs: list[dict],
    processor,
    device: str,
) -> torch.Tensor:
    import whisper

    model = load_model(base, adapter, device)
    samples = []
    with torch.inference_mode():
        for index, job in enumerate(jobs, 1):
            batch = processor.feature_extractor(
                whisper.load_audio(job["wav"]),
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            )
            features = batch.input_features.to(
                device, dtype=next(model.parameters()).dtype
            )
            outputs = model.get_base_model().model.encoder(
                features, output_hidden_states=True, return_dict=True
            )
            pooled = [
                masked_mean(hidden, batch.attention_mask).squeeze(0).float().cpu()
                for hidden in outputs.hidden_states
            ]
            samples.append(torch.stack(pooled))
            if index % 20 == 0 or index == len(jobs):
                print(f"{Path(adapter).parent.name}: {index}/{len(jobs)}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.stack(samples)  # [samples, layers, hidden]


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    gram_x, gram_y = x @ x.T, y @ y.T
    numerator = (gram_x * gram_y).sum()
    denominator = torch.linalg.vector_norm(gram_x) * torch.linalg.vector_norm(gram_y)
    return float(numerator / denominator) if float(denominator) else 0.0


def bootstrap_cka_delta(
    clean_first: torch.Tensor,
    clean_second: torch.Tensor,
    meeting_first: torch.Tensor,
    meeting_second: torch.Tensor,
    repeats: int,
    seed: int,
) -> list[dict]:
    generator = torch.Generator().manual_seed(seed)
    output = []
    for layer in range(clean_first.shape[1]):
        deltas = []
        for _ in range(repeats):
            clean_idx = torch.randint(len(clean_first), (len(clean_first),), generator=generator)
            meeting_idx = torch.randint(len(meeting_first), (len(meeting_first),), generator=generator)
            clean_cka = linear_cka(clean_first[clean_idx, layer], clean_second[clean_idx, layer])
            meeting_cka = linear_cka(meeting_first[meeting_idx, layer], meeting_second[meeting_idx, layer])
            deltas.append(meeting_cka - clean_cka)
        values = torch.tensor(deltas)
        output.append({
            "layer": layer,
            "delta_mean": float(values.mean()),
            "ci95_low": float(torch.quantile(values, 0.025)),
            "ci95_high": float(torch.quantile(values, 0.975)),
            "fraction_below_zero": float((values < 0).float().mean()),
        })
    return output


def layer_metrics(first: torch.Tensor, second: torch.Tensor) -> list[dict]:
    if first.shape != second.shape:
        raise ValueError(f"activation shape mismatch: {first.shape} vs {second.shape}")
    result = []
    for layer in range(first.shape[1]):
        x, y = first[:, layer], second[:, layer]
        cosine = F.cosine_similarity(x, y, dim=1)
        relative_change = torch.linalg.vector_norm(y - x, dim=1) / torch.linalg.vector_norm(
            x, dim=1
        ).clamp_min(1e-12)
        result.append(
            {
                "layer": layer,
                "linear_cka": linear_cka(x, y),
                "paired_cosine_mean": float(cosine.mean()),
                "paired_cosine_std": float(cosine.std(unbiased=True)),
                "relative_change_mean": float(relative_change.mean()),
                "relative_change_std": float(relative_change.std(unbiased=True)),
            }
        )
    return result


def depth_summary(rows: list[dict]) -> dict[str, dict[str, float]]:
    last = max(row["layer"] for row in rows)
    groups = {"early": [], "middle": [], "late": []}
    for row in rows:
        relative = row["layer"] / max(1, last)
        key = "early" if relative < 1 / 3 else "middle" if relative < 2 / 3 else "late"
        groups[key].append(row)
    return {
        name: {
            "n_layers": len(group),
            "linear_cka_mean": sum(row["linear_cka"] for row in group) / len(group),
            "paired_cosine_mean": sum(row["paired_cosine_mean"] for row in group) / len(group),
            "relative_change_mean": sum(row["relative_change_mean"] for row in group) / len(group),
        }
        for name, group in groups.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-manifest", required=True)
    parser.add_argument("--meeting-manifest", required=True)
    parser.add_argument("--clean-condition", default="", help="e.g. clean for a mixed stress manifest")
    parser.add_argument("--meeting-condition", default="")
    parser.add_argument("--clean-source", default="")
    parser.add_argument("--meeting-source", default="")
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--stage2", required=True)
    parser.add_argument("--base", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260916)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", default="results/h2a_h3a_activation_cka.json")
    args = parser.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    from transformers import WhisperProcessor

    processor = WhisperProcessor.from_pretrained(args.base, language="zh", task="transcribe")
    conditions = {
        "clean": read_jobs(
            Path(args.clean_manifest), args.limit, args.seed,
            args.clean_condition, args.clean_source,
        ),
        "meeting": read_jobs(
            Path(args.meeting_manifest), args.limit, args.seed + 1,
            args.meeting_condition, args.meeting_source,
        ),
    }
    output = {
        "protocol": {
            "comparison": "same utterances within each condition; H2-A versus H3-A-H2A",
            "representation": "valid-frame masked mean of every Whisper encoder hidden state",
            "metric": "linear CKA plus paired cosine and relative L2 change",
            "base": args.base,
            "stage1": args.stage1,
            "stage2": args.stage2,
            "limit_per_condition": args.limit,
            "seed": args.seed,
            "bootstrap_repeats": args.bootstrap,
            "device": device,
        },
        "conditions": {},
    }
    activations = {}
    for condition, jobs in conditions.items():
        print(f"\n== {condition}: n={len(jobs)} ==", flush=True)
        first = collect(args.base, args.stage1, jobs, processor, device)
        second = collect(args.base, args.stage2, jobs, processor, device)
        layers = layer_metrics(first, second)
        output["conditions"][condition] = {
            "n": len(jobs),
            "ids": [job["id"] for job in jobs],
            "layers": layers,
            "depth": depth_summary(layers),
        }
        activations[condition] = (first, second)

    clean = output["conditions"]["clean"]["layers"]
    meeting = output["conditions"]["meeting"]["layers"]
    output["meeting_minus_clean"] = [
        {
            "layer": clean_row["layer"],
            "linear_cka_delta": meeting_row["linear_cka"] - clean_row["linear_cka"],
            "paired_cosine_delta": meeting_row["paired_cosine_mean"] - clean_row["paired_cosine_mean"],
            "relative_change_delta": meeting_row["relative_change_mean"] - clean_row["relative_change_mean"],
        }
        for clean_row, meeting_row in zip(clean, meeting)
    ]
    output["bootstrap_cka_delta"] = bootstrap_cka_delta(
        activations["clean"][0], activations["clean"][1],
        activations["meeting"][0], activations["meeting"][1],
        args.bootstrap, args.seed + 2,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        condition: value["depth"] for condition, value in output["conditions"].items()
    }, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
