#!/usr/bin/env python3
"""OpenAI Whisper BasicTextNormalizer (non-English), vendored.

Source: https://github.com/openai/whisper/blob/main/whisper/normalizers/basic.py
(MIT). split_letters is omitted so we do not need the `regex` package.

Paper public-benchmark protocol: apply this, then strip remaining whitespace
and compute character CER. Not EnglishTextNormalizer. Not Wenet text_norm.
"""
from __future__ import annotations

import re
import unicodedata

ADDITIONAL_DIACRITICS = {
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "ß": "ss",
    "ẞ": "SS",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "th",
    "ł": "l",
    "Ł": "L",
}


def remove_symbols_and_diacritics(s: str, keep: str = "") -> str:
    return "".join(
        (
            c
            if c in keep
            else (
                ADDITIONAL_DIACRITICS[c]
                if c in ADDITIONAL_DIACRITICS
                else (
                    ""
                    if unicodedata.category(c) == "Mn"
                    else " "
                    if unicodedata.category(c)[0] in "MSP"
                    else c
                )
            )
        )
        for c in unicodedata.normalize("NFKD", s)
    )


def remove_symbols(s: str) -> str:
    return "".join(
        " " if unicodedata.category(c)[0] in "MSP" else c
        for c in unicodedata.normalize("NFKC", s)
    )


class BasicTextNormalizer:
    def __init__(self, remove_diacritics: bool = False) -> None:
        self.clean = remove_symbols_and_diacritics if remove_diacritics else remove_symbols

    def __call__(self, s: str) -> str:
        s = s.lower()
        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)
        s = re.sub(r"\(([^)]+?)\)", "", s)
        s = self.clean(s).lower()
        s = re.sub(r"\s+", " ", s)
        return s.strip()


_BASIC = BasicTextNormalizer(remove_diacritics=False)


def whisper_basic_then_chars(s: str) -> str:
    """Whisper BasicTextNormalizer, then remove spaces for Chinese character CER."""
    return re.sub(r"\s+", "", _BASIC(s or ""))
