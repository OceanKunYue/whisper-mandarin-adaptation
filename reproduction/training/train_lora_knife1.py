#!/usr/bin/env python3
"""第一刀：LoRA 微调 Whisper turbo（AISHELL 子集 + 难桶 TTS）。"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import whisper
from torch.utils.data import Dataset

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = "data/ft_mix_train.jsonl"
DEFAULT_OUT = "exp/lora_knife1"


from reproduction.evaluation.eval_data_utils import refuse_eval_only_row


def load_audio(path: str, target_sr: int = 16000) -> np.ndarray:
    wav = whisper.load_audio(path)
    max_len = target_sr * 30
    if wav.shape[0] > max_len:
        wav = wav[:max_len]
    return wav


class MixJsonl(Dataset):
    def __init__(self, path: Path, processor, limit: int = 0):
        self.processor = processor
        self.rows = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                refuse_eval_only_row(rec, str(path))
                # Keep empty transcripts: silence/noise negative samples use text="".
                if Path(rec["wav"]).is_file() and rec.get("text") is not None:
                    self.rows.append(rec)
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict:
        rec = self.rows[idx]
        audio = load_audio(rec["wav"])
        feats = self.processor.feature_extractor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.squeeze(0)
        labels = self.processor.tokenizer(
            rec["text"],
            return_tensors="pt",
        ).input_ids.squeeze(0)
        return {"input_features": feats, "labels": labels}


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch.input_ids.masked_fill(labels_batch.attention_mask.ne(1), -100)
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--model", default="openai/whisper-large-v3-turbo")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=-1)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import (
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    if not torch.cuda.is_available():
        raise SystemExit("cuda not available; LoRA needs GPU")

    processor = WhisperProcessor.from_pretrained(args.model, language="zh", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
    )
    model.config.forced_decoder_ids = None
    model.config.suppress_tokens = []
    model.generation_config.language = "zh"
    model.generation_config.task = "transcribe"
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    data = MixJsonl(Path(args.manifest), processor, limit=args.limit)
    if not data:
        raise SystemExit(f"empty dataset: {args.manifest}")
    print(f"n={len(data)} model={args.model} gpu={torch.cuda.get_device_name(0)}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targs = Seq2SeqTrainingArguments(
        output_dir=str(out),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=0.05,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        fp16=True,
        logging_steps=20,
        save_steps=2000,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to=[],
        predict_with_generate=False,
        label_names=["labels"],
        max_grad_norm=1.0,
    )
    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=data,
        data_collator=Collator(processor, model.config.decoder_start_token_id),
        processing_class=processor,
    )
    trainer.train()
    trainer.save_model(str(out / "adapter"))
    processor.save_pretrained(str(out / "adapter"))
    meta = {
        "n": len(data),
        "model": args.model,
        "r": args.r,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "manifest": args.manifest,
        "gpu": torch.cuda.get_device_name(0),
    }
    (out / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {out / 'adapter'}", flush=True)


if __name__ == "__main__":
    main()
