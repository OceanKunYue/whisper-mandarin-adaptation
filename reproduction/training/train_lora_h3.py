#!/usr/bin/env python3
"""Continue an existing Whisper Turbo LoRA on an H3 cross-domain mix."""
from __future__ import annotations

import argparse
import inspect
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from reproduction.evaluation.asr_official_eval import PROTOCOL, corpus_cer, exact_rate
from reproduction.training.train_lora_context_h2 import (
    SpeechDataset,
    estimated_update_steps,
    load_records,
    make_compat_trainer,
    sha256,
)
from reproduction.training.train_lora_knife1 import Collator


def metrics_fn(processor, dev_rows: list[dict]):
    def compute(prediction) -> dict[str, float]:
        pred = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
        labels = np.asarray(prediction.label_ids).copy()
        labels[labels == -100] = processor.tokenizer.pad_token_id
        hyps = processor.tokenizer.batch_decode(pred, skip_special_tokens=True)
        refs = processor.tokenizer.batch_decode(labels, skip_special_tokens=True)
        scored = [{"gold": r, "hyp": h} for r, h in zip(refs, hyps)]
        result = {
            "corpus_cer": corpus_cer(scored, "gold", "hyp"),
            "exact": exact_rate(scored, "gold", "hyp"),
        }
        source_cers = []
        for source in sorted({str(r["source"]) for r in dev_rows}):
            subset = [x for x, row in zip(scored, dev_rows) if str(row["source"]) == source]
            key = "".join(c if c.isalnum() else "_" for c in source).strip("_")
            value = corpus_cer(subset, "gold", "hyp")
            result[f"{key}_corpus_cer"] = value
            result[f"{key}_exact"] = exact_rate(subset, "gold", "hyp")
            if value is not None:
                source_cers.append(value)
        result["macro_corpus_cer"] = sum(source_cers) / len(source_cers)
        return result
    return compute


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--dev-manifest", required=True)
    ap.add_argument("--resume-adapter", required=True)
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--eval-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--lr-scheduler-type", default="cosine", choices=("linear", "cosine"))
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260911)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    adapter, out = Path(args.resume_adapter), Path(args.out)
    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"missing resume adapter: {adapter}")
    if (out / "adapter" / "adapter_config.json").is_file():
        raise SystemExit(f"refusing to overwrite completed adapter: {out / 'adapter'}")
    train_path, dev_path = Path(args.train_manifest), Path(args.dev_manifest)
    train_rows = load_records(train_path, "train", args.limit_train)
    dev_rows = load_records(dev_path, "dev", args.limit_dev)
    overlap = {str(Path(r["wav"]).resolve()) for r in train_rows} & {str(Path(r["wav"]).resolve()) for r in dev_rows}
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
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
    model.print_trainable_parameters()

    out.mkdir(parents=True, exist_ok=True)
    total_steps = estimated_update_steps(len(train_rows), args.batch_size, args.grad_accum, args.epochs, args.max_steps)
    kwargs = dict(
        output_dir=str(out), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type=args.lr_scheduler_type,
        num_train_epochs=args.epochs, max_steps=args.max_steps, fp16=True,
        logging_steps=20, eval_steps=args.eval_steps, save_steps=args.eval_steps,
        save_total_limit=args.save_total_limit, load_best_model_at_end=True,
        metric_for_best_model="macro_corpus_cer", greater_is_better=False,
        remove_unused_columns=False, dataloader_num_workers=2, report_to=[],
        predict_with_generate=True, generation_max_length=128, generation_num_beams=1,
        label_names=["labels"], max_grad_norm=1.0, seed=args.seed, data_seed=args.seed,
    )
    params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = args.warmup_ratio
        warmup = {"warmup_ratio": args.warmup_ratio}
    else:
        steps = math.ceil(total_steps * args.warmup_ratio)
        kwargs["warmup_steps"] = steps
        warmup = {"warmup_ratio_requested": args.warmup_ratio, "warmup_steps": steps}
    kwargs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "steps"
    targs = Seq2SeqTrainingArguments(**kwargs)
    Trainer = make_compat_trainer(Seq2SeqTrainer)
    trainer = Trainer(
        model=model, args=targs, train_dataset=SpeechDataset(train_rows, processor),
        eval_dataset=SpeechDataset(dev_rows, processor),
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        compute_metrics=metrics_fn(processor, dev_rows), processing_class=processor,
    )
    result = trainer.train()
    final = trainer.evaluate()
    adapter_out = out / "adapter"
    trainer.save_model(str(adapter_out))
    processor.save_pretrained(str(adapter_out))
    meta = {
        "kind": "h3a_cross_domain_lora_continuation", "base_model": args.model,
        "resume_adapter": str(adapter), "adapter": str(adapter_out),
        "train_manifest": str(train_path), "train_manifest_sha256": sha256(train_path),
        "dev_manifest": str(dev_path), "dev_manifest_sha256": sha256(dev_path),
        "n_train": len(train_rows), "n_dev": len(dev_rows),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "dev_by_source": dict(Counter(r["source"] for r in dev_rows)),
        "speed_perturbation": False, "lr": args.lr,
        "lr_scheduler_type": args.lr_scheduler_type, "warmup": warmup,
        "max_steps": args.max_steps, "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric, "train_metrics": result.metrics,
        "final_dev_metrics": final, "metric_protocol": PROTOCOL,
        "test_used_for_selection": False,
    }
    (out / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
