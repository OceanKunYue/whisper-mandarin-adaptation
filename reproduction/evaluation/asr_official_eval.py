#!/usr/bin/env python3
"""Public Mandarin ASR scoring: Whisper BasicTextNormalizer + character CER.

Use this for AISHELL / Common Voice / FLEURS / WenetSpeech paper tables.
Do not mix with the old light regex norm or Wenet text_norm on the same table.
Homophone target-word eval stays on error_types (light) unless you change it.
"""
from __future__ import annotations

from reproduction.evaluation.whisper_basic_norm import whisper_basic_then_chars

PROTOCOL = "whisper.BasicTextNormalizer+strip_space_char_CER"


def norm(s: str) -> str:
    return whisper_basic_then_chars(s)


def sentence_cer(ref: str, hyp: str) -> float:
    r, h = list(norm(ref)), list(norm(hyp))
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rc == hc else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


def edits(ref: str, hyp: str) -> int:
    rr, hh = list(norm(ref)), list(norm(hyp))
    if not rr:
        return 0 if not hh else len(hh)
    dp = list(range(len(hh) + 1))
    for i, rc in enumerate(rr, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(hh, 1):
            cur = dp[j]
            dp[j] = prev if rc == hc else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def corpus_cer(rows: list[dict], gold_key: str, hyp_key: str) -> float | None:
    e = n = 0
    for rec in rows:
        gold = rec.get(gold_key) or ""
        hyp = rec.get(hyp_key) or ""
        rr = list(norm(gold))
        if not rr:
            continue
        e += edits(gold, hyp)
        n += len(rr)
    return round(e / n, 6) if n else None


def exact_rate(rows: list[dict], gold_key: str, hyp_key: str) -> float | None:
    if not rows:
        return None
    ok = 0
    for rec in rows:
        if norm(rec.get(gold_key) or "") == norm(rec.get(hyp_key) or ""):
            ok += 1
    return round(ok / len(rows), 6)
