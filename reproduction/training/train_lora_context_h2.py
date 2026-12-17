#!/usr/bin/env python3
"""Train an independent H2 rsLoRA from raw Whisper Turbo with dev CER selection."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from reproduction.evaluation.asr_official_eval import PROTOCOL, corpus_cer, exact_rate
from reproduction.evaluation.eval_data_utils import is_eval_only_row, load_audio
from reproduction.training.train_lora_knife1 import Collator

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
DEFAULT_TRAIN = "data/h2/aishell_train_60000.jsonl"
DEFAULT_DEV = "data/h2/aishell_dev_1000.jsonl"
DEFAULT_OUT = "exp/lora_homophone_context_h2"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path, split: str, limit: int = 0, require_wav: bool = True) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing {split} manifest: {path}")
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            uid = str(rec.get("id") or "")
            wav = Path(str(rec.get("wav") or ""))
            text = str(rec.get("text") or "").strip()
            actual_split = str(rec.get("split") or "").lower()
            if split == "train" and is_eval_only_row(rec):
                raise SystemExit(f"{path}: refusing eval-only training row {uid}")
            allowed = {"dev", "validation"} if split == "dev" else {"train"}
            if actual_split not in allowed:
                raise SystemExit(f"{path}: row {uid} split={actual_split!r}, expected {sorted(allowed)}")
            if not uid or not text:
                raise SystemExit(f"{path}: empty id/text in {split} row")
            if require_wav and not wav.is_file():
                raise SystemExit(f"{path}: missing WAV for {uid}: {wav}")
            key = str(wav.resolve()) if wav.exists() else str(wav)
            if key in seen:
                raise SystemExit(f"{path}: duplicate audio {wav}")
            seen.add(key)
            rows.append(rec)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise SystemExit(f"empty {split} manifest: {path}")
    return rows


def refuse_output(out: Path) -> None:
    forbidden = {"lora_knife3", "lora_nospeech_k3", "lora_homophone_ce"}
    overlap = forbidden.intersection(out.parts)
    if overlap:
        raise SystemExit(f"refusing to overwrite frozen adapter {sorted(overlap)[0]}: {out}")
    if (out / "adapter" / "adapter_config.json").is_file():
        raise SystemExit(f"refusing to overwrite completed H2 adapter: {out / 'adapter'}")


def estimated_update_steps(
    n_train: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    max_steps: int,
) -> int:
    """Estimate single-GPU optimizer steps for warmup compatibility."""
    if max_steps > 0:
        return max_steps
    batches_per_epoch = math.ceil(n_train / batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / grad_accum)
    return max(1, math.ceil(updates_per_epoch * epochs))


class SpeechDataset(Dataset):
    def __init__(self, rows: list[dict], processor):
        self.rows = rows
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        rec = self.rows[index]
        audio = load_audio(Path(rec["wav"]))
        if len(audio) > 16000 * 30:
            audio = audio[: 16000 * 30]
        feats = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features.squeeze(0)
        labels = self.processor.tokenizer(rec["text"], return_tensors="pt").input_ids.squeeze(0)
        return {"input_features": feats, "labels": labels}


def make_compute_metrics(processor, dev_rows: list[dict]):
    def compute_metrics(prediction) -> dict[str, float]:
        pred_ids = prediction.predictions
        if isinstance(pred_ids, tuple):
            pred_ids = pred_ids[0]
        label_ids = np.asarray(prediction.label_ids).copy()
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        refs = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
        rows = [{"gold": ref, "hyp": hyp} for ref, hyp in zip(refs, hyps)]
        metrics = {
            "corpus_cer": corpus_cer(rows, "gold", "hyp"),
            "exact": exact_rate(rows, "gold", "hyp"),
        }
        if len(rows) == len(dev_rows):
            sources = sorted({str(rec.get("source") or "unknown") for rec in dev_rows})
            for source in sources:
                key = "".join(ch if ch.isalnum() else "_" for ch in source).strip("_")
                subset = [
                    result
                    for result, rec in zip(rows, dev_rows)
                    if str(rec.get("source") or "unknown") == source
                ]
                metrics[f"{key}_corpus_cer"] = corpus_cer(subset, "gold", "hyp")
                metrics[f"{key}_exact"] = exact_rate(subset, "gold", "hyp")
        return metrics

    return compute_metrics


def make_compat_trainer(Seq2SeqTrainer):
    """Cast Whisper features before old Transformers' generate() path."""
    class CompatSeq2SeqTrainer(Seq2SeqTrainer):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            features = inputs.get("input_features")
            if features is not None:
                parameter = next(model.parameters())
                if features.dtype != parameter.dtype:
                    inputs = dict(inputs)
                    inputs["input_features"] = features.to(dtype=parameter.dtype)
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)

    return CompatSeq2SeqTrainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", default=DEFAULT_TRAIN)
    ap.add_argument("--dev-manifest", default=DEFAULT_DEV)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument(
        "--no-rslora",
        action="store_true",
        help="Use standard LoRA scaling (alpha/r) instead of rsLoRA (alpha/sqrt(r)).",
    )
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--eval-steps", type=int, default=500)
    ap.add_argument("--save-total-limit", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=20260909)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if not torch.cuda.is_available():
        raise SystemExit("cuda not available; H2 training requires a GPU")
    out = Path(args.out)
    refuse_output(out)
    train_path, dev_path = Path(args.train_manifest), Path(args.dev_manifest)
    train_rows = load_records(train_path, "train", args.limit_train)
    dev_rows = load_records(dev_path, "dev", args.limit_dev)
    train_wavs = {str(Path(row["wav"]).resolve()) for row in train_rows}
    overlap = train_wavs.intersection(str(Path(row["wav"]).resolve()) for row in dev_rows)
    if overlap:
        raise SystemExit(f"train/dev audio overlap: {next(iter(overlap))}")

    processor = WhisperProcessor.from_pretrained(args.model, language="zh", task="transcribe")
    base = WhisperForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.float16)
    base.config.forced_decoder_ids = None
    base.config.suppress_tokens = []
    base.config.use_cache = False
    base.generation_config.language = "zh"
    base.generation_config.task = "transcribe"
    try:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    except TypeError:
        # Compatibility with the older Transformers release used by the cloud image.
        base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        use_rslora=not args.no_rslora,
        target_modules=TARGET_MODULES,
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(base, lora)
    model.print_trainable_parameters()

    train_data = SpeechDataset(train_rows, processor)
    dev_data = SpeechDataset(dev_rows, processor)
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        fp16=True,
        logging_steps=20,
        eval_steps=args.eval_steps,
        save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="corpus_cer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to=[],
        predict_with_generate=True,
        generation_max_length=128,
        generation_num_beams=1,
        label_names=["labels"],
        max_grad_norm=1.0,
        seed=args.seed,
        data_seed=args.seed,
    )
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    total_update_steps = estimated_update_steps(
        len(train_rows), args.batch_size, args.grad_accum, args.epochs, args.max_steps
    )
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = args.warmup_ratio
        warmup_setting = {"warmup_ratio": args.warmup_ratio}
    else:
        warmup_steps = math.ceil(total_update_steps * args.warmup_ratio)
        kwargs["warmup_steps"] = warmup_steps
        warmup_setting = {
            "warmup_ratio_requested": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "estimated_total_update_steps": total_update_steps,
        }
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    else:
        kwargs["evaluation_strategy"] = "steps"
    targs = Seq2SeqTrainingArguments(**kwargs)
    print(
        f"H2 raw-base rsLoRA train={len(train_rows)} dev={len(dev_rows)} "
        f"lr={args.lr} r={args.r} alpha={args.alpha} out={out} "
        f"gpu={torch.cuda.get_device_name(0)} protocol={PROTOCOL} "
        f"warmup={warmup_setting}",
        flush=True,
    )
    CompatSeq2SeqTrainer = make_compat_trainer(Seq2SeqTrainer)
    trainer = CompatSeq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_data,
        eval_dataset=dev_data,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=make_compute_metrics(processor, dev_rows),
        processing_class=processor,
    )
    result = trainer.train()
    final_metrics = trainer.evaluate()
    adapter_out = out / "adapter"
    trainer.save_model(str(adapter_out))
    processor.save_pretrained(str(adapter_out))
    meta = {
        "kind": "homophone_context_h2_public_pilot",
        "base_model": args.model,
        "resume_adapter": None,
        "adapter": str(adapter_out),
        "train_manifest": str(train_path),
        "train_manifest_sha256": sha256(train_path),
        "dev_manifest": str(dev_path),
        "dev_manifest_sha256": sha256(dev_path),
        "n_train": len(train_rows),
        "n_dev": len(dev_rows),
        "train_by_source": dict(Counter(row.get("source") for row in train_rows)),
        "r": args.r,
        "alpha": args.alpha,
        "use_rslora": not args.no_rslora,
        "target_modules": TARGET_MODULES,
        "lr": args.lr,
        "warmup_ratio": args.warmup_ratio,
        "warmup_setting": warmup_setting,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "seed": args.seed,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "train_metrics": result.metrics,
        "final_dev_metrics": final_metrics,
        "metric_protocol": PROTOCOL,
        "test_used_for_selection": False,
        "product_path": "not shipped; research-only until frozen public regression passes",
    }
    (out / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
