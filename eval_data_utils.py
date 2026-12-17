#!/usr/bin/env python3
"""Shared helpers for deterministic ASR evaluation-set construction."""
from __future__ import annotations

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 16000
EVAL_ONLY_KINDS = frozenset(
    {
        "asr_long_pause",
        "asr_longform",
        "asr_stress",
        "dynamic_guard_dev",
        "qwen_teacher_eval",
        "public_figure_eval",
        "watch_name_eval",
        "watch_tts_corpus_eval",
        "homophone_ce_eval",
    }
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing manifest: {path}")
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            if row.get("kind") in EVAL_ONLY_KINDS:
                row = {**row, **eval_only_fields()}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary(path: Path, summary: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def require_new_manifest(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise SystemExit(f"refusing to overwrite {path}; pass --overwrite intentionally")


def _read_pcm16_wav(path: Path) -> np.ndarray | None:
    try:
        with wave.open(str(path), "rb") as handle:
            if (
                handle.getframerate() != SR
                or handle.getnchannels() != 1
                or handle.getsampwidth() != 2
                or handle.getcomptype() != "NONE"
            ):
                return None
            raw = handle.readframes(handle.getnframes())
    except (wave.Error, EOFError):
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def load_audio(path: Path) -> np.ndarray:
    """Load arbitrary audio as mono 16 kHz float32, with a fast PCM WAV path."""
    if not path.is_file():
        raise FileNotFoundError(path)
    audio = _read_pcm16_wav(path)
    if audio is not None:
        return audio
    result = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
            "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def write_wav(path: Path, audio: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1.0:
        audio = audio / peak
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes(pcm.tobytes())


def seconds(audio: np.ndarray) -> float:
    return len(audio) / SR


def eval_only_fields() -> dict:
    return {"do_not_train": True, "evaluation_only": True, "training_use": False}


def is_eval_only_row(rec: dict) -> bool:
    if rec.get("do_not_train") is True or rec.get("evaluation_only") is True:
        return True
    return rec.get("kind") in EVAL_ONLY_KINDS


def refuse_eval_only_row(rec: dict, src: str) -> None:
    if is_eval_only_row(rec):
        raise SystemExit(
            f"{src}: refusing eval-only row id={rec.get('id')!r} kind={rec.get('kind')!r}; "
            "long-pause / longform / stress sets must not enter training"
        )


def stamp_eval_only_jsonl(path: Path) -> int:
    """Rewrite an eval JSONL so every eval-kind row has do_not_train / evaluation_only."""
    rows = read_jsonl(path)
    n = 0
    for row in rows:
        if row.get("kind") in EVAL_ONLY_KINDS:
            row.update(eval_only_fields())
            n += 1
    write_jsonl(path, rows)
    return n


def silence(duration: float) -> np.ndarray:
    return np.zeros(max(0, round(duration * SR)), dtype=np.float32)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2) + 1e-12))


def match_noise(
    noise: np.ndarray,
    n: int,
    rng: np.random.Generator,
    start: int | None = None,
) -> np.ndarray:
    if not len(noise):
        raise ValueError("empty noise audio")
    if len(noise) >= n:
        max_start = max(0, len(noise) - n)
        if start is None:
            start = int(rng.integers(0, max_start + 1)) if max_start else 0
        else:
            start = int(start) % (max_start + 1) if max_start else 0
        return noise[start : start + n]
    repeats = int(np.ceil(n / len(noise)))
    return np.tile(noise, repeats)[:n]


def noise_crop_start(noise: np.ndarray, n: int, rng: np.random.Generator) -> int:
    if len(noise) > n:
        return int(rng.integers(0, len(noise) - n + 1))
    return 0


def mix_snr(
    speech: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    start: int | None = None,
) -> np.ndarray:
    noise = match_noise(noise, len(speech), rng, start=start)
    speech_power = float(np.mean(speech.astype(np.float64) ** 2) + 1e-12)
    noise_power = float(np.mean(noise.astype(np.float64) ** 2) + 1e-12)
    scale = np.sqrt(speech_power / (noise_power * (10.0 ** (snr_db / 10.0))))
    mixed = speech + noise * scale
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def validate_asr_rows(rows: list[dict]) -> list[dict]:
    valid = []
    for row in rows:
        if not (row.get("text") or "").strip():
            continue
        wav = Path(row.get("wav") or "")
        if not wav.is_file():
            continue
        valid.append(row)
    if not valid:
        raise SystemExit("no readable ASR rows with non-empty transcripts")
    return valid


def validate_dns_dev(rows: list[dict]) -> list[dict]:
    valid = []
    for row in rows:
        screen = row.get("speech_screen") or {}
        if (
            row.get("split") == "dev"
            and row.get("kind") == "no_speech"
            and row.get("speech_leakage_checked")
            and screen.get("detected") is False
            and Path(row.get("wav") or "").is_file()
        ):
            valid.append(row)
    if not valid:
        raise SystemExit("no valid DNS dev accepted rows; do not substitute train/test")
    return valid


def speaker_id(row: dict) -> str:
    uid = str(row.get("id") or "")
    return uid.rsplit("W", 1)[0] if "W" in uid else uid
