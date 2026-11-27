from bharat_rag.tokenize import fold_devanagari, raw_tokens, stem_hindi, tokenize


def test_devanagari_words_are_single_tokens_and_danda_is_dropped():
    assert raw_tokens("किसान सम्मान निधि। योजना॥") == ["किसान", "सम्मान", "निधि", "योजना"]


def test_vowel_signs_virama_and_conjuncts_stay_inside_token():
    # Conjuncts (त्र, त्त) and the virama must not split a word.
    assert raw_tokens("प्रधानमंत्री छात्रवृत्ति") == ["प्रधानमंत्री", "छात्रवृत्ति"]


def test_mixed_script_text_and_lowercasing():
    assert raw_tokens("PM-KISAN योजना e-KYC") == ["pm", "kisan", "योजना", "e", "kyc"]


def test_devanagari_digits_and_thousand_separators_normalised():
    assert "6000" in tokenize("₹६,००० प्रति वर्ष")
    assert "6000" in tokenize("Rs. 6,000 per year")


def test_stopwords_removed_in_all_three_languages():
    assert tokenize("किसान के लिए क्या है") == ["किसान"]
    assert tokenize("who is eligible for the scheme") == ["eligible", "scheme"]
    assert tokenize("kisan ke liye kaun hai") == ["kisan"]


def test_keep_stopwords_flag():
    assert tokenize("किसान के लिए", keep_stopwords=True)[0] == "किसान"
    assert len(tokenize("किसान के लिए", keep_stopwords=True)) == 3


def test_hindi_light_stemming_merges_plural_forms():
    assert stem_hindi("किसानों") == "किसान"
    assert stem_hindi("योजनाओं") == stem_hindi("योजना")
    assert stem_hindi("लाभार्थियों") == stem_hindi("लाभार्थी")
    # never strips a word down to almost nothing
    assert stem_hindi("को") == "को"


def test_nukta_and_chandrabindu_variants_fold_together():
    assert fold_devanagari("ज़मीन") == "जमीन"
    assert fold_devanagari("गाँव") == "गांव"
    assert tokenize("ज़मीन") == tokenize("जमीन")


def test_english_plurals():
    assert tokenize("farmers families benefits") == ["farmer", "family", "benefit"]
