"""Document loading (PDF / TXT / MD) and chunking."""

from __future__ import annotations

import codecs
import itertools
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from bharat_rag.text import detect_script, normalize_text, split_sentences, unwrap_lines

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")
_SENTENCE_END = ("।", "॥", ".", "?", "!")


@dataclass(frozen=True)
class Page:
    """One page of extracted text. TXT/MD files are a single page (page=1)."""

    source: str
    page: int
    text: str
    title: str = ""


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page: int
    text: str
    title: str = ""
    lang: str = ""

    @property
    def citation(self) -> str:
        return f"[{self.source}:{self.page}]"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(**data)


# --- loading -----------------------------------------------------------------

_MD_LINE_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|>\s?|[-*+]\s+)")
_MD_EMPHASIS_RE = re.compile(r"(\*\*|__|`)")


def strip_markdown(text: str) -> str:
    """Remove the Markdown syntax that would otherwise end up in chunks and prompts.

    Only line prefixes (headings, quotes, bullets) and bold/code markers are
    removed; the line structure is kept so headings stay separate sentences.
    """
    lines = text.split("\n")
    return "\n".join(_MD_EMPHASIS_RE.sub("", _MD_LINE_PREFIX_RE.sub("", ln)) for ln in lines)


def _guess_title(text: str, fallback: str) -> str:
    for line in text.split("\n"):
        line = line.strip().lstrip("#").strip()
        if line:
            return line[:120]
    return fallback


def read_text_file(path: Path) -> str:
    """Read a TXT/MD file as UTF-8 (with or without BOM) or BOM-marked UTF-16.

    Windows Notepad's "Unicode" encoding is UTF-16 with a BOM. Anything else
    that is not valid UTF-8 (e.g. a legacy code page) is rejected with a clear
    message instead of being decoded into garbage.
    """
    data = path.read_bytes()
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"not valid UTF-8 text (byte {exc.start}); re-save the file as UTF-8"
        ) from exc


def load_file(path: Path, *, source: str | None = None) -> list[Page]:
    """Load a single file into pages. ``source`` defaults to the file name."""
    source = source or path.name
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path, source)
    if suffix in (".txt", ".md"):
        text = normalize_text(read_text_file(path))
        if suffix == ".md":
            text = normalize_text(strip_markdown(text))
        if not text:
            log.warning("%s is empty, skipping", source)
            return []
        return [Page(source=source, page=1, text=text, title=_guess_title(text, path.stem))]
    raise ValueError(f"Unsupported file type: {path.suffix} (supported: {SUPPORTED_SUFFIXES})")


def _load_pdf(path: Path, source: str) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[Page] = []
    title = ""
    meta = reader.metadata
    if meta is not None and meta.title:
        title = str(meta.title)
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = unwrap_lines(normalize_text(pdf_page.extract_text() or ""))
        if not text:
            log.warning("%s page %d has no extractable text (scanned?)", source, i)
            continue
        if not title:
            title = _guess_title(text, path.stem)
        pages.append(Page(source=source, page=i, text=text, title=title))
    return pages


def iter_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        yield root
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path


def load_directory(root: Path) -> list[Page]:
    """Load all supported files under ``root``. Sources are paths relative to root."""
    pages: list[Page] = []
    base = root if root.is_dir() else root.parent
    for path in iter_files(root):
        source = path.relative_to(base).as_posix()
        try:
            pages.extend(load_file(path, source=source))
        except Exception as exc:  # one bad PDF should not abort the whole ingest
            log.error("Skipping %s: %s", source, exc)
    return pages


# --- chunking ----------------------------------------------------------------


def _join_sentences(sentences: list[str]) -> str:
    """Join with spaces, but keep headings / list items (no end punctuation) on their own line."""
    out = sentences[0]
    for prev, sent in itertools.pairwise(sentences):
        out += (" " if prev.endswith(_SENTENCE_END) else "\n") + sent
    return out


def chunk_page(page: Page, *, max_chars: int = 700, overlap_sentences: int = 1) -> list[Chunk]:
    """Greedy sentence packing into chunks of at most ``max_chars``.

    Consecutive chunks share ``overlap_sentences`` sentences so that a fact
    split across a boundary is still retrievable. A single sentence longer
    than ``max_chars`` becomes its own chunk (it is never cut mid-sentence).
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")

    sentences = split_sentences(page.text)
    groups: list[list[str]] = []
    current: list[str] = []
    size = 0
    for sent in sentences:
        extra = len(sent) + (1 if current else 0)
        if current and size + extra > max_chars:
            groups.append(current)
            carry = current[-overlap_sentences:] if overlap_sentences else []
            # Don't let the overlap alone overflow the next chunk.
            while carry and sum(len(s) + 1 for s in carry) + len(sent) > max_chars:
                carry = carry[1:]
            current = list(carry)
            size = sum(len(s) + 1 for s in current) - 1 if current else 0
            extra = len(sent) + (1 if current else 0)
        current.append(sent)
        size += extra
    if current:
        groups.append(current)

    chunks: list[Chunk] = []
    for i, group in enumerate(groups):
        text = _join_sentences(group)
        script = detect_script(text)
        lang = {"devanagari": "hi", "latin": "en"}.get(script, "mixed")
        chunks.append(
            Chunk(
                id=f"{page.source}#p{page.page}#c{i}",
                source=page.source,
                page=page.page,
                text=text,
                title=page.title,
                lang=lang,
            )
        )
    return chunks


def chunk_pages(
    pages: Iterable[Page], *, max_chars: int = 700, overlap_sentences: int = 1
) -> list[Chunk]:
    out: list[Chunk] = []
    for page in pages:
        out.extend(chunk_page(page, max_chars=max_chars, overlap_sentences=overlap_sentences))
    return out
