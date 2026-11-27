from pathlib import Path

import pytest

from bharat_rag.documents import Page, chunk_page, load_directory, load_file, strip_markdown


def _page(text: str) -> Page:
    return Page(source="doc.md", page=3, text=text, title="Doc")


def test_chunk_respects_max_chars_and_keeps_metadata():
    sentences = [f"वाक्य संख्या {i} यहाँ है।" for i in range(20)]
    chunks = chunk_page(_page(" ".join(sentences)), max_chars=80, overlap_sentences=0)
    assert len(chunks) > 1
    assert all(len(c.text) <= 80 for c in chunks)
    assert all(c.source == "doc.md" and c.page == 3 and c.title == "Doc" for c in chunks)
    assert [c.id for c in chunks][:2] == ["doc.md#p3#c0", "doc.md#p3#c1"]
    assert chunks[0].citation == "[doc.md:3]"
    # Without overlap every sentence is kept exactly once, in order.
    assert " ".join(c.text for c in chunks) == " ".join(sentences)


def test_chunk_overlap_repeats_last_sentence():
    text = "One sentence here. Two sentence here. Three sentence here. Four sentence here."
    chunks = chunk_page(_page(text), max_chars=40, overlap_sentences=1)
    assert [c.text for c in chunks] == [
        "One sentence here. Two sentence here.",
        "Two sentence here. Three sentence here.",
        "Three sentence here. Four sentence here.",
    ]


def test_long_sentence_is_not_cut():
    long_sentence = ("शब्द " * 100).strip() + "।"
    chunks = chunk_page(_page(long_sentence), max_chars=50)
    assert len(chunks) == 1
    assert chunks[0].text.endswith("।")


def test_chunk_language_tag():
    assert chunk_page(_page("यह हिंदी है।"))[0].lang == "hi"
    assert chunk_page(_page("This is English."))[0].lang == "en"


def test_invalid_chunk_settings():
    with pytest.raises(ValueError):
        chunk_page(_page("x"), max_chars=0)
    with pytest.raises(ValueError):
        chunk_page(_page("x"), overlap_sentences=-1)


def test_load_txt_and_md(tmp_path: Path):
    (tmp_path / "a.md").write_text("# शीर्षक\n\nपहला वाक्य।", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("Plain text.", encoding="utf-8")
    (tmp_path / "ignored.docx").write_bytes(b"nope")
    pages = load_directory(tmp_path)
    assert [(p.source, p.page) for p in pages] == [("a.md", 1), ("sub/b.txt", 1)]
    assert pages[0].title == "शीर्षक"


def test_load_pdf_pages_with_page_numbers(example_docs: Path):
    pages = load_file(example_docs / "synthetic_gram_jal_circular_en.pdf")
    assert [p.page for p in pages] == [1, 2]
    assert "Village Water Committee" in pages[0].text
    # hard-wrapped PDF lines are re-joined into sentences
    assert "functional household tap connection" in pages[0].text
    assert "Rs. 50" in pages[1].text


def test_unsupported_file_type(tmp_path: Path):
    path = tmp_path / "x.docx"
    path.write_bytes(b"")
    with pytest.raises(ValueError):
        load_file(path)


def test_strip_markdown_removes_syntax_but_keeps_lines():
    text = "# Title\n> quoted note\n- **bold** item\nplain `code`"
    assert strip_markdown(text) == "Title\nquoted note\nbold item\nplain code"


def test_headings_stay_on_their_own_line_inside_a_chunk():
    chunks = chunk_page(_page("Who is eligible\nA farmer family. Owns land."), max_chars=200)
    assert chunks[0].text == "Who is eligible\nA farmer family. Owns land."


def test_load_txt_utf16_and_utf8_bom(tmp_path: Path):
    (tmp_path / "notepad_unicode.txt").write_bytes("राशन कार्ड शुल्क".encode("utf-16"))
    (tmp_path / "bom.txt").write_bytes("﻿Ration card fee".encode())
    assert load_file(tmp_path / "notepad_unicode.txt")[0].text == "राशन कार्ड शुल्क"
    assert load_file(tmp_path / "bom.txt")[0].text == "Ration card fee"


def test_load_txt_legacy_encoding_has_clear_error(tmp_path: Path):
    path = tmp_path / "cp1252.txt"
    path.write_bytes("café".encode("cp1252"))
    with pytest.raises(ValueError, match="re-save the file as UTF-8"):
        load_file(path)


def test_empty_text_file_yields_no_pages(tmp_path: Path):
    (tmp_path / "empty.md").write_text("", encoding="utf-8")
    assert load_file(tmp_path / "empty.md") == []
