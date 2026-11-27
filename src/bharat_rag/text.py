"""Unicode normalisation, sentence splitting and script detection.

Everything here is pure-Python and dependency free so it can be unit-tested
without any model or network access.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

Script = Literal["devanagari", "latin", "mixed", "unknown"]

# Characters that frequently sneak in from PDFs / web copy and break matching.
_ZERO_WIDTH = {
    "​": "",  # zero width space
    "﻿": "",  # BOM
    "­": "",  # soft hyphen
    " ": " ",  # no-break space
}
# ZWJ / ZWNJ are meaningful inside Devanagari conjuncts in a few fonts, but for
# retrieval they only create spurious token variants, so we drop them too.
_JOINERS = {"‌": "", "‍": ""}

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Return NFC-normalised text with invisible characters and odd spacing cleaned up.

    NFC matters for Hindi: the same visible word can be encoded as a precomposed
    nukta letter (e.g. U+095B "ज़") or as base + combining nukta ("ज" + U+093C).
    PDFs and keyboards disagree, so we canonicalise before anything else.
    """
    text = unicodedata.normalize("NFC", text)
    for src, dst in {**_ZERO_WIDTH, **_JOINERS}.items():
        text = text.replace(src, dst)
    text = _WS_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def devanagari_digits_to_ascii(text: str) -> str:
    """Map Devanagari digits (०-९) to ASCII so "₹६,०००" and "₹6,000" match."""
    return text.translate(_DEVANAGARI_DIGITS)


def is_devanagari_char(ch: str) -> bool:
    return "ऀ" <= ch <= "ॿ" or "꣠" <= ch <= "ꣿ"


def detect_script(text: str) -> Script:
    """Classify text by the share of Devanagari vs Latin letters."""
    deva = sum(1 for ch in text if is_devanagari_char(ch) and ch.isalpha())
    # isalpha() is False for Devanagari vowel signs, so count those as well.
    deva += sum(1 for ch in text if is_devanagari_char(ch) and unicodedata.category(ch) == "Mc")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    total = deva + latin
    if total == 0:
        return "unknown"
    share = deva / total
    if share >= 0.8:
        return "devanagari"
    if share <= 0.2:
        return "latin"
    return "mixed"


# --- sentence splitting -------------------------------------------------------

# Sentence enders: Devanagari danda (।), double danda (॥), and ? ! .
# A full stop only ends a sentence when followed by whitespace, so "2.5" and
# "pmkisan.gov.in" stay intact. A few common abbreviations are protected.
_ABBREVIATIONS = (
    "Rs.",
    "e.g.",
    "i.e.",
    "etc.",
    "No.",
    "Dr.",
    "Mr.",
    "Mrs.",
    "Smt.",
    "Shri.",
    "vs.",
)
_SENT_END_RE = re.compile(r"(?<=[।॥?!])\s*|(?<=\.)\s+")
_NUMBERED_ITEM_RE = re.compile(r"^(\d{1,3})\.\s+")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences, Devanagari-aware.

    Line breaks are treated as hard boundaries (headings, list items and table
    rows in government documents are usually one per line).
    """
    sentences: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # "1. Objective" is a numbered heading, not a one-word sentence.
        protected = _NUMBERED_ITEM_RE.sub("\\1\x01 ", line)
        for i, abbr in enumerate(_ABBREVIATIONS):
            protected = protected.replace(abbr, f"\x00{i}\x00")
        for piece in _SENT_END_RE.split(protected):
            piece = piece.strip()
            if not piece:
                continue
            for i, abbr in enumerate(_ABBREVIATIONS):
                piece = piece.replace(f"\x00{i}\x00", abbr)
            sentences.append(piece.replace("\x01", "."))
    return sentences


_TERMINAL = tuple("।॥.?!:;")


def unwrap_lines(text: str, *, min_wrapped_len: int = 40) -> str:
    """Re-join lines that a PDF hard-wrapped in the middle of a sentence.

    A line is joined with the next one when it does not end in terminal
    punctuation and either the next line starts with a lower-case Latin letter,
    or both lines are Devanagari and the current line is long enough to look
    wrapped (Devanagari has no letter case to go by). Headings and list items
    are short or end in punctuation, so they stay on their own line.
    """
    lines = text.split("\n")
    out: list[str] = []
    for line in lines:
        if out and line and out[-1] and not out[-1].endswith(_TERMINAL):
            prev = out[-1]
            if line[0].islower() or (
                is_devanagari_char(line[0])
                and is_devanagari_char(prev[-1])
                and len(prev) >= min_wrapped_len
            ):
                out[-1] = f"{prev} {line}"
                continue
        out.append(line)
    return "\n".join(out)
