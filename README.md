# bharat-rag

[![CI](https://github.com/mayank-urnextdoor/bharat-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mayank-urnextdoor/bharat-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Ask questions about Indian public documents in Hindi, English or Hinglish, and get answers with citations.**

```text
$ bharat-rag ask "PM Kisan ke liye kaun eligible hai?"
```

bharat-rag is a small, readable retrieval-augmented generation (RAG) pipeline for
government scheme guidelines, circulars and FAQs. Many of these documents exist
only in Hindi, or only in English, while people ask about them in whichever
language (and script) they are comfortable with. Most RAG starters assume English
text and whitespace tokenization; this project takes Devanagari seriously.

> [!IMPORTANT]
> **Not affiliated with the Government of India.** The sample documents in
> `examples/docs/` are for testing only: two are simplified, unofficial summaries
> of real schemes (with links to the official portals), the rest are fictional.
> Do not rely on this tool, or on its sample data, for official information.

**Status:** alpha (0.1.0). There is first release [v0.1.0](https://github.com/mayank-urnextdoor/bharat-rag/releases/tag/v0.1.0), not on PyPI yet;
install from a clone or from GitHub (see [Quickstart](#quickstart)). Retrieval
works fully offline; generated answers need an Anthropic API key.

**Contents:** [Features](#features) · [Quickstart](#quickstart) ·
[CLI reference](#cli-reference) · [HTTP API](#http-api) ·
[Example output](#example-output) · [Architecture](#architecture) ·
[Evaluation](#evaluation) · [Design notes](#design-notes) ·
[Limitations](#limitations) · [Roadmap](#roadmap) · [Development](#development)

## Features

- **Ingestion**: PDF (via `pypdf`), TXT and Markdown; Unicode NFC normalisation,
  invisible-character cleanup, PDF line unwrapping, and Devanagari-aware sentence
  splitting on `।`, `॥`, `?`, `!` and `.` (without breaking `2.5`, `Rs.` or URLs).
- **Chunking**: sentence packing up to a character budget, with sentence overlap
  and `source` + `page` metadata on every chunk.
- **Hybrid retrieval**: BM25 (`rank-bm25`) with a mixed-script tokenizer
  (Devanagari + Latin, stopwords for Hindi / English / Hinglish, light Hindi suffix
  stemming, nukta and chandrabindu folding, Devanagari digits to ASCII), plus
  optional multilingual dense embeddings, fused with **Reciprocal Rank Fusion**.
- **Fully offline with BM25 only**. Dense retrieval is an optional extra.
- **Query handling**: script and language detection (`hi` / `en` / `hinglish`), and
  a small bilingual glossary that expands romanised Hindi (`kisan`, `yojana`,
  `kist` ...) to Devanagari and English terms, and Hindi terms to English.
- **Grounded answers** with Claude: answer only from retrieved excerpts, cite
  `[source:page]`, reply in the user's language, or say "not found in documents".
  Citations in the answer are checked against what was actually retrieved.
- **CLI** (`ingest`, `ask`, `eval`, `serve`) and a minimal **FastAPI** `/ask` endpoint.
- **Eval harness** measuring retrieval hit@k and MRR per language.

## Quickstart

```bash
git clone https://github.com/mayank-urnextdoor/bharat-rag
cd bharat-rag
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .                  # core: BM25 + Claude
pip install -e ".[api]"           # optional: FastAPI server
pip install -e ".[dense]"         # optional: multilingual embeddings (PyTorch, large download)

bharat-rag ingest examples/docs                 # builds ./.bharat_rag/
bharat-rag ask "PM Kisan ke liye kaun eligible hai?" --retrieve-only

export ANTHROPIC_API_KEY=sk-ant-...             # enables generated answers
                                                # (PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-...")
bharat-rag ask "पीएम-किसान में एक किस्त कितने रुपये की होती है?"
```

Without an API key, `ask` falls back to `--retrieve-only` and prints the top chunks.

The package is not on PyPI. To use the CLI or library on your own documents
without a clone, install from GitHub (the sample docs and eval set are not
included in that install):

```bash
pip install "git+https://github.com/mayank-urnextdoor/bharat-rag"
pip install "bharat-rag[api] @ git+https://github.com/mayank-urnextdoor/bharat-rag"
```

### Indexing your own documents

```bash
bharat-rag ingest ./my_docs                    # folder (searched recursively) or a single file
```

- Supported: `.pdf` (text layer only), `.txt` and `.md`. Text files must be UTF-8
  (with or without BOM) or UTF-16 with a BOM (Notepad's "Unicode"); other
  encodings are skipped with a "re-save the file as UTF-8" error. Other file types
  in the folder are ignored.
- Empty files, unreadable files and scanned PDF pages without a text layer are
  skipped with a warning, and the summary line says how many files were skipped.
- **`ingest` rebuilds the index from scratch and replaces whatever was in
  `--index-dir`** (default `./.bharat_rag/`); it does not append. To search your
  documents together with the samples, put them all in one folder, or keep
  separate indexes with `--index-dir`. Citations use the file path relative to the
  ingested folder, e.g. `[circulars/notice.pdf:2]`.

## CLI reference

```bash
bharat-rag ingest ./my_pdfs --index-dir ./idx --chunk-chars 900 --overlap 1 --dense
bharat-rag ask "..." --index-dir ./idx -k 8 --json --model claude-sonnet-5-5
bharat-rag eval evals/qa.jsonl
bharat-rag serve --port 8000                   # POST /ask, GET /health
```

| Command | Options (default) |
|---|---|
| `ingest DOCS` | `--index-dir` (`.bharat_rag`), `--chunk-chars` (700), `--overlap` sentences (1), `--dense`, `--dense-model` |
| `ask QUESTION` | `--index-dir`, `-k`/`--top-k` (5), `--retrieve-only`, `--model` (`claude-sonnet-5-5`), `--no-dense`, `--json` |
| `eval QA_FILE` | `--index-dir`, `--no-dense`, `--json` |
| `serve` | `--index-dir`, `--host` (`127.0.0.1`), `--port` (8000); needs the `api` extra |

Global flags: `--version`, `-v`/`--verbose` (debug logging).

## HTTP API

```bash
bharat-rag serve --port 8000                   # terminal 1 (needs the api extra)

# terminal 2
curl -s -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Ration card banwane mein kitne din lagte hain?", "k": 3}'
```

`/ask` accepts `{"question", "k", "retrieve_only"}` (`question` up to 2000
characters, `k` from 1 to 20) and returns the answer, the detected language,
validated citations and the retrieved chunks. Without an LLM configured it returns
`503` unless `retrieve_only` is `true`, so add `"retrieve_only": true` to the
example above if you have no API key. Interactive API docs are at
`http://localhost:8000/docs`.

> [!WARNING]
> The server has no authentication or rate limiting. It binds to `127.0.0.1` by
> default; don't expose it to a network without putting your own auth in front,
> since every `/ask` call can spend your Anthropic credits.

On Windows PowerShell 5.1, `curl` is an alias for `Invoke-WebRequest` and the quoting
above breaks. Use `Invoke-RestMethod`, and send the body as UTF-8 bytes, or Hindi
text arrives as `???`. Responses declare `charset=utf-8`, so Hindi in the reply
displays correctly:

```powershell
$body = @{ question = "राशन कार्ड का शुल्क कितना है?"; k = 3; retrieve_only = $true } | ConvertTo-Json
Invoke-RestMethod http://localhost:8000/ask -Method Post -ContentType "application/json; charset=utf-8" `
  -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

With `curl` on any OS, Devanagari is safest in a UTF-8 file: `curl ... --data-binary @question.json`.

## Example output

All output below is copied from a real run on the sample corpus (long chunk text
trimmed with `...`). **This run had no `ANTHROPIC_API_KEY`, so it shows retrieval
only.** No generated answers are shown because none were produced, and I did not
want to paste invented ones.

Hinglish question, answered from both the English and the Hindi PM-KISAN summary:

```text
$ bharat-rag ask "PM Kisan ke liye kaun eligible hai?" --retrieve-only -k 3
[language: hinglish]

1. [pm_kisan_en.md:1]  rrf=0.0164  (bm25=1)
   PM-KISAN (Pradhan Mantri Kisan Samman Nidhi) - simplified summary Sample document for testing -
   not official. This is a short, simplified summary written for the bharat-rag demo. ...

2. [pm_kisan_en.md:1]  rrf=0.0161  (bm25=2)
   Who is eligible A farmer family means husband, wife and minor children who together own
   cultivable land as per land records of the State or Union Territory. ...

3. [pm_kisan_hi.md:1]  rrf=0.0159  (bm25=3)
   पीएम-किसान (प्रधानमंत्री किसान सम्मान निधि) - सरल सारांश परीक्षण के लिए नमूना दस्तावेज़ -
   आधिकारिक नहीं। ...
```

Hindi question about a document that exists only in English (the glossary maps
`राशन` and `कार्ड` to `ration` and `card`):

```text
$ bharat-rag ask "नए राशन कार्ड के लिए कितना शुल्क देना होता है?" --retrieve-only -k 2
[language: hi]

1. [synthetic_ration_card_faq_en.md:1]  rrf=0.0164  (bm25=1)
   Digital Ration Card - Frequently Asked Questions (Udaharan Pradesh) Sample document for testing
   - not official. This FAQ is entirely fictional. ...

2. [synthetic_ration_card_faq_en.md:1]  rrf=0.0161  (bm25=2)
   How much grain will my family receive? Priority households receive 5 kg of food grain per person
   per month. ...
```

The right *document* is found, but the chunk that actually answers the fee
question (Q4) is not in the top 2. See the limitations.

Hinglish question against the sample PDF, through the API (server started with
`bharat-rag serve --port 8765`):

```text
$ curl -s -X POST localhost:8765/ask -H "Content-Type: application/json" \
    -d '{"question": "Gaon ki pani samiti mein kitni mahilayein honi chahiye?", "k": 1, "retrieve_only": true}'
{
    "question": "Gaon ki pani samiti mein kitni mahilayein honi chahiye?",
    "language": "hinglish",
    "answer": null,
    "found": true,
    "citations": [],
    "unknown_citations": [],
    "chunks": [
        {
            "id": "synthetic_gram_jal_circular_en.pdf#p1#c0",
            "source": "synthetic_gram_jal_circular_en.pdf",
            "page": 1,
            "text": "... Each gram panchayat shall form a Village Water Committee of 10 members. At least 50 percent of the members shall be women.",
            "title": "Gram Jal Suraksha Yojana - sample circular (fictional)",
            "lang": "en",
            "citation": "[synthetic_gram_jal_circular_en.pdf:1]",
            ...
```

With a key set, the prompt (see `src/bharat_rag/prompt.py`) asks Claude to answer
in the question's language and to cite every fact as `[source:page]`; the CLI then
lists the sources and warns if the answer cites anything that was not retrieved.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["bharat-rag ingest"]
        D[PDF / TXT / MD] --> L[Load + NFC normalise<br/>PDF line unwrap]
        L --> S[Sentence split<br/>। ॥ ? ! .]
        S --> C[Chunk with overlap<br/>source + page]
        C --> I[(index.json<br/>+ embeddings.npz)]
    end

    subgraph Ask["bharat-rag ask / POST /ask"]
        Q[Question] --> QA[Detect language<br/>hi / en / hinglish]
        QA --> X[Glossary expansion<br/>kisan → किसान, farmer]
        X --> B[BM25<br/>mixed-script tokenizer]
        Q --> E[Dense encoder<br/>optional]
        B --> F[Reciprocal Rank Fusion]
        E --> F
        F --> P[Grounded prompt<br/>excerpts + rules]
        P --> M[Claude<br/>LLMProvider interface]
        M --> A[Answer + checked citations]
        F -. retrieve-only .-> R[Top chunks]
    end

    I --> B
    I --> E
```

| Module | Responsibility |
|---|---|
| `text.py` | NFC normalisation, sentence splitting, script detection, PDF line unwrapping |
| `tokenize.py` | Mixed-script BM25 tokenizer, stopwords, light stemming |
| `query.py` | Language detection, Hinglish / bilingual glossary expansion |
| `documents.py` | Loaders and chunking |
| `retrieval.py` | BM25, dense retriever, RRF, hybrid search |
| `index.py` | On-disk index (`index.json`, optional `embeddings.npz`) |
| `prompt.py` | Grounded prompt, citation parsing |
| `llm.py` | `LLMProvider` protocol and the Anthropic implementation |
| `pipeline.py` | Retrieve, prompt, answer, validate citations |
| `cli.py`, `api.py`, `evaluate.py` | Interfaces and the eval harness |

## Evaluation

`evals/qa.jsonl` has 30 questions (12 English, 10 Hindi, 8 Hinglish) over the
sample corpus, each with the document(s) that answer it. A question is a hit@k if
any of the top-k chunks comes from an expected document.

```bash
bharat-rag ingest examples/docs && bharat-rag eval evals/qa.jsonl
```

Results from my run (BM25 only, no embeddings, default settings):

| subset | n | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| all | 30 | 0.87 | 0.97 | 0.97 | 0.90 |
| en | 12 | 0.83 | 0.92 | 0.92 | 0.86 |
| hi | 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| hinglish | 8 | 0.75 | 1.00 | 1.00 | 0.83 |

Same eval with the optional dense extra (`--dense`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, fused with BM25 by RRF):

| subset | n | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| all | 30 | 0.83 | 0.97 | 0.97 | 0.88 |
| en | 12 | 0.83 | 1.00 | 1.00 | 0.89 |
| hi | 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| hinglish | 8 | 0.62 | 0.88 | 0.88 | 0.73 |

(Re-run after the BM25 IDF fix below; the dense numbers did not change.) On this
tiny set, adding embeddings does not help overall: hit@5 is the same and hit@1 /
MRR are slightly lower than BM25 alone. It rescues the English
question about a Hindi-only FAQ (q12), but it **hurts Hinglish**
(q27 drops out of the top 5), because this small encoder handles romanised Hindi
poorly and RRF lets it out-vote the glossary-expanded BM25 ranking. With only 30
questions these differences are one or two queries each; don't read much into them.

How to read these numbers honestly:

- **The eval is tiny and was written by the same person who wrote the documents and
  the glossary.** It catches regressions; it is not a benchmark. The commit history
  shows how the numbers moved: adding Devanagari-to-English glossary expansion took
  overall hit@5 from 0.90 to 0.97 (it fixed exactly the Hindi-question /
  English-document failures it was written for), a later sentence-splitting fix
  moved one question from rank 1 to rank 2, and switching BM25 to the always-positive
  Lucene IDF (a bug fix: with the classic IDF, a term found in half or more of the
  chunks scored zero, so a one-file index matched nothing) moved q18 from rank 2 to
  rank 1 (hit@1 0.83 to 0.87, MRR 0.88 to 0.90).
- It measures **document-level** retrieval. A hit does not guarantee the answering
  chunk is in the top k.
- The one remaining miss at k=5 (q12, an English question about a Hindi-only FAQ
  with no glossary overlap) is the kind of cross-lingual query BM25 cannot solve;
  the dense extra fixes it, at the cost of a Hinglish miss (see above). Weighting
  the two retrievers by query language is on the roadmap.
- Answer quality (faithfulness, citation accuracy) is **not** evaluated yet.

## Design notes

- **Why BM25 first?** It runs anywhere, needs no GPU or model download, and is easy
  to debug: you can see exactly which tokens matched. Dense retrieval is layered on
  through RRF rather than replacing it.
- **Why RRF?** BM25 scores and cosine similarities are on different scales. RRF only
  uses ranks (`1 / (60 + rank)`), so no score calibration is needed.
- **Why a glossary instead of transliteration?** Romanised Hindi has no standard
  spelling (`kisan`, `kisaan`, `kissan`). A small, explicit table of domain words
  is predictable and testable; a general transliterator would add a dependency and
  still guess. The glossary is in `query.py` and easy to extend.
- **Prompt-injection hygiene**: excerpts are wrapped in tags and the system prompt
  says their content is data, not instructions. Citations are parsed and checked.
- **Model**: defaults to `claude-sonnet-5-5` with `effort: low`, which is plenty for
  short grounded answers. Server-side refusal fallback is enabled so a false-positive
  policy decline is retried on the API's default fallback model; pass
  `AnthropicProvider(fallbacks=False)` to turn it off. Any class with a
  `complete(system, user) -> str` method can replace the provider.

## Limitations

- Retrieval quality on real, long government PDFs has not been measured; the
  sample corpus is seven short files.
- Scanned PDFs (images) are skipped; there is no OCR. Many older Hindi PDFs also use
  legacy non-Unicode fonts (e.g. Kruti Dev), which extract as unreadable text.
- The sample PDF is Latin-only because the generator uses a built-in PDF font.
- The tokenizer handles Devanagari and Latin only, not other Indic scripts.
- The Hindi stemmer is a light suffix stripper and will sometimes over- or
  under-stem. Hinglish support is limited to the glossary.
- The first chunk of each file (title plus disclaimer) ranks high for many queries
  because it repeats the scheme name.
- Chunks are per page; a sentence that continues across a PDF page break is split.
- No answer-level evaluation, no reranker, no streaming.

## Roadmap

- [ ] Answer-level eval: citation precision and "not found" accuracy
- [ ] Language-aware fusion weights (e.g. trust BM25 + glossary more for Hinglish)
- [ ] Cross-encoder reranking of the fused candidates
- [ ] OCR fallback for scanned PDFs, and detection of legacy-font Hindi text
- [ ] More Indic scripts (Bengali, Gurmukhi, Gujarati, Tamil ...)
- [ ] A larger, independently written eval set on real public documents
- [ ] Streaming answers in the API

## Development

```bash
pip install -e ".[dev,api]"
ruff check . && ruff format --check . && mypy && pytest -q
```

The test suite runs offline: the LLM, the Anthropic client and the embedding model
are all faked. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2026 Mayank
