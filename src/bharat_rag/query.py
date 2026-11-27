"""Query analysis: language detection and light Hinglish handling.

Honest scope: we do *not* do general transliteration. Romanised Hindi has no
standard spelling ("kisan", "kisaan", "kissan"), so instead we keep a small,
hand-curated glossary of words that matter for government-scheme questions
and expand them to their Devanagari (and English) forms before BM25 search.
Words outside the glossary are searched as typed. Dense retrieval, when
enabled, covers some of the remaining gap because the multilingual encoder
has seen romanised Hindi.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from bharat_rag.text import detect_script
from bharat_rag.tokenize import HINGLISH_STOPWORDS, raw_tokens, tokenize

Language = Literal["hi", "en", "hinglish"]

# romanised form(s) -> expansion terms (Devanagari first, then English)
_GLOSSARY: dict[tuple[str, ...], tuple[str, ...]] = {
    ("kisan", "kisaan", "kissan"): ("किसान", "farmer"),
    ("yojana", "yojna", "yojnaa"): ("योजना", "scheme"),
    ("pm",): ("पीएम",),
    ("pradhan", "pradhaan"): ("प्रधान",),
    ("mantri",): ("मंत्री",),
    ("samman", "sammaan"): ("सम्मान",),
    ("nidhi",): ("निधि",),
    ("paisa", "paise", "rashi", "raashi", "rakam"): ("राशि", "amount"),
    ("kisht", "kist", "kishte", "kiston"): ("किस्त", "instalment"),
    ("patra", "paatra", "yogya", "eligible"): ("पात्र", "eligible", "eligibility"),
    ("labh", "laabh", "fayda", "faida"): ("लाभ", "benefit"),
    ("labharthi", "laabharthi"): ("लाभार्थी", "beneficiary"),
    ("aavedan", "avedan", "apply"): ("आवेदन", "apply", "application"),
    ("dastavez", "dastavej", "kagaz", "kagzat", "documents"): ("दस्तावेज़", "document"),
    ("zameen", "jameen", "bhumi", "bhoomi", "khet"): ("भूमि", "ज़मीन", "land"),
    ("parivar", "pariwar"): ("परिवार", "family"),
    ("ilaj", "ilaaj", "upchar", "upchaar"): ("इलाज", "उपचार", "treatment"),
    ("aspatal", "aspataal", "hospital"): ("अस्पताल", "hospital"),
    ("bima", "beema"): ("बीमा", "insurance"),
    ("swasthya", "sehat"): ("स्वास्थ्य", "health"),
    ("chhatravritti", "chatravritti", "scholarship"): ("छात्रवृत्ति", "scholarship"),
    ("chhatra", "chatra", "vidyarthi"): ("छात्र", "विद्यार्थी", "student"),
    ("aay", "aamdani", "income"): ("आय", "income"),
    ("antim", "aakhri", "akhri", "last"): ("अंतिम", "last"),
    ("tithi", "tareekh", "tarikh", "date"): ("तिथि", "तारीख", "date"),
    ("ration", "raashan", "rashan"): ("राशन", "ration"),
    ("card",): ("कार्ड", "card"),
    ("aadhaar", "aadhar", "adhar"): ("आधार", "aadhaar"),
    ("bank", "khata", "khaata"): ("बैंक", "खाता", "bank", "account"),
    ("pension",): ("पेंशन", "pension"),
    ("shikayat", "shikaayat", "complaint"): ("शिकायत", "complaint", "grievance"),
    ("helpline",): ("हेल्पलाइन", "helpline"),
    ("sarkari", "sarkaar", "sarkar"): ("सरकारी", "सरकार", "government"),
    ("naukri", "rozgar", "rojgar"): ("रोज़गार", "employment"),
    ("pani", "paani", "jal"): ("जल", "पानी", "water"),
    ("gaon", "gaanv", "gram"): ("ग्राम", "गाँव", "village"),
    ("mahila", "aurat"): ("महिला", "women"),
    ("umar", "umr", "aayu", "age"): ("आयु", "उम्र", "age"),
}

GLOSSARY: dict[str, tuple[str, ...]] = {
    variant: expansions for variants, expansions in _GLOSSARY.items() for variant in variants
}

# A query needs this many romanised-Hindi function words to count as Hinglish.
_HINGLISH_MIN_MARKERS = 1
_HINGLISH_STRONG_MARKERS = frozenset(
    """
    hai hain kya kaun kon kaise kitna kitne kitni milta milti milega milegi chahiye
    liye mein kab kahan kise kisko kare karna karein hota hoti kis ke ka ki
    """.split()
)


@dataclass(frozen=True)
class QueryInfo:
    text: str
    language: Language
    script: str
    tokens: list[str] = field(default_factory=list)
    expansions: list[str] = field(default_factory=list)

    @property
    def search_tokens(self) -> list[str]:
        return self.tokens + self.expansions


def detect_language(text: str) -> Language:
    """Detect hi / en / hinglish for a short query."""
    script = detect_script(text)
    if script in ("devanagari", "mixed"):
        return "hi"
    words = raw_tokens(text)
    markers = sum(1 for w in words if w in _HINGLISH_STRONG_MARKERS)
    # "in", "to", "is" are also English words, so they never count as markers.
    if markers >= _HINGLISH_MIN_MARKERS and _looks_hinglish(words):
        return "hinglish"
    return "en"


def _looks_hinglish(words: list[str]) -> bool:
    if not words:
        return False
    hinglish_hits = sum(1 for w in words if w in HINGLISH_STOPWORDS or w in GLOSSARY)
    # Short Hinglish questions are dominated by function words; English
    # questions rarely contain more than one of them.
    return hinglish_hits / len(words) >= 0.3


def _build_devanagari_glossary() -> dict[str, tuple[str, ...]]:
    """Reverse direction: normalised Devanagari token -> English glossary terms."""
    reverse: dict[str, list[str]] = {}
    for expansions in _GLOSSARY.values():
        english = [t for t in expansions if t.isascii()]
        for term in expansions:
            if term.isascii():
                continue
            for tok in tokenize(term):
                reverse.setdefault(tok, [])
                reverse[tok].extend(e for e in english if e not in reverse[tok])
    return {k: tuple(v) for k, v in reverse.items() if v}


DEVANAGARI_GLOSSARY = _build_devanagari_glossary()


def expand_query(text: str, language: Language | None = None) -> list[str]:
    """Return extra BM25 tokens from the bilingual glossary.

    * Latin-script words (Hinglish or English) found in the glossary expand to
      their Devanagari and English equivalents.
    * Devanagari words found in the glossary expand to English equivalents, so
      a Hindi question can still match an English-only document.
    """
    language = language or detect_language(text)
    extra: list[str] = []
    if language == "hi":
        for tok in tokenize(text):
            for term in DEVANAGARI_GLOSSARY.get(tok, ()):
                extra.extend(tokenize(term))
    for word in raw_tokens(text):
        for term in GLOSSARY.get(word, ()):
            extra.extend(tokenize(term))
    return list(dict.fromkeys(extra))  # de-duplicate, keep order


def analyze_query(text: str) -> QueryInfo:
    language = detect_language(text)
    tokens = tokenize(text)
    expansions = [t for t in expand_query(text, language) if t not in tokens]
    return QueryInfo(
        text=text,
        language=language,
        script=detect_script(text),
        tokens=tokens,
        expansions=expansions,
    )
