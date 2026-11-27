import unicodedata

from bharat_rag.text import detect_script, normalize_text, split_sentences, unwrap_lines


def test_normalize_text_composes_to_nfc():
    decomposed = "ज़मीन"  # ज + combining nukta + मीन
    out = normalize_text(decomposed)
    assert out == unicodedata.normalize("NFC", decomposed)
    assert unicodedata.is_normalized("NFC", out)


def test_normalize_text_strips_invisible_characters_and_spaces():
    text = "﻿किसान​  योजना  \n\n\n\n next"
    assert normalize_text(text) == "किसान योजना\n\nnext"


def test_split_sentences_on_danda_and_question_mark():
    text = "यह पहला वाक्य है। क्या यह दूसरा है? हाँ! अंत॥ Last one."
    assert split_sentences(text) == [
        "यह पहला वाक्य है।",
        "क्या यह दूसरा है?",
        "हाँ!",
        "अंत॥",
        "Last one.",
    ]


def test_split_sentences_without_space_after_danda():
    assert split_sentences("पहला।दूसरा।") == ["पहला।", "दूसरा।"]


def test_split_sentences_keeps_decimals_urls_and_abbreviations():
    text = "Rs. 2.5 lakh is given. See pmkisan.gov.in for details, e.g. FAQs."
    assert split_sentences(text) == [
        "Rs. 2.5 lakh is given.",
        "See pmkisan.gov.in for details, e.g. FAQs.",
    ]


def test_split_sentences_keeps_numbered_headings_together():
    assert split_sentences("1. Objective\n12. Funding. More text.") == [
        "1. Objective",
        "12. Funding.",
        "More text.",
    ]


def test_split_sentences_treats_newlines_as_boundaries():
    assert split_sentences("## Heading\nBody text") == ["## Heading", "Body text"]


def test_detect_script():
    assert detect_script("पीएम किसान योजना") == "devanagari"
    assert detect_script("PM Kisan ke liye") == "latin"
    assert detect_script("PM-KISAN योजना क्या है") == "mixed"
    assert detect_script("2026 ₹ 6,000") == "unknown"


def test_unwrap_lines_joins_wrapped_sentences_but_not_headings():
    text = (
        "1. Objective\nThe scheme gives every household a functional\n"
        "household tap connection.\n2. Coverage"
    )
    assert unwrap_lines(text) == (
        "1. Objective\nThe scheme gives every household a functional household tap connection.\n"
        "2. Coverage"
    )
