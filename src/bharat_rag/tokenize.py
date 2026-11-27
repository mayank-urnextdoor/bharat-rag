"""Tokenizer for mixed Devanagari + Latin text, used by BM25.

Design goals (in order): predictable, fast, dependency free, good enough.

* Devanagari runs (letters + vowel signs + virama + nukta) form one token.
  Danda (।, ॥) and Devanagari digits are *not* part of word tokens.
* Latin text is lower-cased and split on non-alphanumerics.
* Devanagari digits are mapped to ASCII so numbers match across scripts.
* A small stopword list per language, plus a *light* suffix-stripping stemmer
  for Hindi (in the spirit of Ramanathan & Rao, 2003) and English plurals.

This is deliberately simple. It is not a morphological analyser.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from bharat_rag.text import devanagari_digits_to_ascii, normalize_text

TOKENIZER_VERSION = "1"

# U+0900–U+0963 covers Devanagari letters, signs, virama, nukta and the
# vocalic extensions; U+0964/U+0965 are danda and are excluded on purpose.
# U+0971–U+097F are extra letters used for Marathi/Sindhi etc.
_TOKEN_RE = re.compile(r"[ऀ-ॣॱ-ॿ꣠-ꣿ]+|[a-z0-9]+")

# Normalise spelling variants that are common in Hindi web/PDF text:
#   nukta forms → base letters (ज़ → ज, फ़ → फ), chandrabindu → anusvara.
_DEVA_FOLD = str.maketrans(
    {
        "़": None,  # combining nukta
        "क़": "क",  # क़ → क
        "ख़": "ख",  # ख़ → ख
        "ग़": "ग",  # ग़ → ग
        "ज़": "ज",  # ज़ → ज
        "ड़": "ड",  # ड़ → ड
        "ढ़": "ढ",  # ढ़ → ढ
        "फ़": "फ",  # फ़ → फ
        "य़": "य",  # य़ → य
        "ँ": "ं",  # chandrabindu → anusvara
    }
)

HINDI_STOPWORDS = frozenset(
    """
    का की के को में से पर और या है हैं था थे थी हो होता होती होते होगा होगी होंगे
    यह ये वह वे इस उस इन उन इसके उसके एक भी ही तो कि जो जा ने कर करें करना करने
    किया किए गया गई गए लिए तक साथ द्वारा अपने अपना अपनी कोई कुछ सभी सब यदि
    अगर तथा एवं जैसे वाले वाली वाला रहा रही रहे जाता जाती जाते जाएगा जाएगी
    क्या कौन कैसे कब कहाँ कहां कितना कितने कितनी किसे किसको
    """.split()
)

ENGLISH_STOPWORDS = frozenset(
    """
    a an the and or of to in on for by with from at as is are was were be been being
    it its this that these those which who whom what when where how why can could
    will would shall should may might must do does did not no yes than then there
    their they them he she his her i we you your our us me my any all each per via
    if into about under over also such only so but
    """.split()
)

# Function words of romanised Hindi ("Hinglish"). Content words such as
# "kisan" or "yojana" are handled by the transliteration glossary instead.
HINGLISH_STOPWORDS = frozenset(
    """
    ka ki ke ko me mein mai main se par aur ya hai hain tha the thi ho hota hoti
    hote hoga hogi yeh ye woh wo vo is us in un ek bhi hi to toh jo ne kar kare
    karna karne kiya kiye gaya gayi liye liya lie tak saath sath apne apna apni koi
    kuch sab agar kya kaun kon kaise kab kahan kitna kitne kitni kise kisko milta
    milti milte milega milegi chahiye hota hai kis
    """.split()
)

STOPWORDS = HINDI_STOPWORDS | ENGLISH_STOPWORDS | HINGLISH_STOPWORDS

# Longest suffixes first. Only stripped if at least two characters remain.
# Consonant-initial suffixes from the original list (ना, ता, ने, कर, ...) are
# left out on purpose: they mangle common nouns such as योजना or जनता.
_HINDI_SUFFIXES = sorted(
    [
        # plural / oblique noun endings
        "ाइयों",
        "ाइयां",
        "ियों",
        "ियां",
        "ाओं",
        "ाएं",
        "ुओं",
        "ुएं",
        "ों",
        "ें",
        "ां",
        # verb / adjective endings
        "ेगा",
        "ेगी",
        "ेंगे",
        "ाना",
        "ाने",
        "ानी",
        "ाकर",
        # derivational
        "ीय",
        "िक",
        "त्व",
        # matras at the end of oblique forms
        "ा",
        "ी",
        "े",
        "ो",
        "ि",
        "ु",
        "ू",
    ],
    key=len,
    reverse=True,
)


def fold_devanagari(token: str) -> str:
    return token.translate(_DEVA_FOLD)


def stem_hindi(token: str) -> str:
    """Strip one common inflectional suffix from a Devanagari token."""
    for suffix in _HINDI_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[: -len(suffix)]
    return token


def stem_english(token: str) -> str:
    """Very light English normalisation: plural endings only."""
    if len(token) <= 3 or token.isdigit():
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and token[-3] in "sxz":
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _is_devanagari_token(token: str) -> bool:
    return "ऀ" <= token[0] <= "ॿ" or "꣠" <= token[0] <= "ꣿ"


def normalize_token(token: str) -> str:
    """Fold + stem a single raw token (already lower-cased)."""
    if _is_devanagari_token(token):
        return stem_hindi(fold_devanagari(token))
    return stem_english(token)


def raw_tokens(text: str) -> list[str]:
    """Split text into lower-cased word tokens without stopword removal or stemming."""
    text = devanagari_digits_to_ascii(normalize_text(text)).lower()
    # Drop thousands separators so "6,000" and "6000" are the same token.
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return _TOKEN_RE.findall(text)


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Tokenize text for BM25: normalise, split, drop stopwords, light-stem."""
    out: list[str] = []
    for tok in raw_tokens(text):
        if not keep_stopwords and fold_devanagari(tok) in STOPWORDS:
            continue
        out.append(normalize_token(tok))
    return out


def tokenize_many(texts: Iterable[str]) -> list[list[str]]:
    return [tokenize(t) for t in texts]
