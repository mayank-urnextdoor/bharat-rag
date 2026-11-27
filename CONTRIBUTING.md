# Contributing to bharat-rag

Thanks for your interest! This is a small project, so the process is light.

## Development setup

```bash
git clone https://github.com/mayank-urnextdoor/bharat-rag
cd bharat-rag
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,api]"
```

Optional dense retrieval (downloads PyTorch and a ~470 MB model on first use):

```bash
pip install -e ".[dense]"
```

## Before opening a pull request

```bash
ruff check .
ruff format --check .
mypy
pytest -q
bharat-rag ingest examples/docs && bharat-rag eval evals/qa.jsonl
```

All of these run offline. Tests must never call a real LLM or download a model:
use the fakes in `tests/` (`FakeLLM`, `FakeEncoder`, the mocked Anthropic client).

## Guidelines

- **Retrieval changes need numbers.** If you touch the tokenizer, query
  expansion, chunking or fusion, paste the `bharat-rag eval` table from before
  and after into the PR description. A change that helps one language but
  hurts another should say so.
- **Don't tune to the eval.** If you add glossary entries or stopwords because
  of a specific failing question, also add new questions that you did not look
  at while making the change.
- **Sample documents** in `examples/docs/` must either be clearly fictional or a
  conservative summary of a public source with a link to the official site,
  and every file must carry the "Sample document for testing - not official"
  notice. Do not add copyrighted or personal data.
- Keep the core install light: new heavy dependencies belong in an optional extra.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit messages
  (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`).

## Good first contributions

- More Hinglish glossary entries (with variant spellings) plus eval questions.
- Loaders for other formats (DOCX, HTML).
- Support for more Indic scripts in the tokenizer (Bengali, Gurmukhi, Tamil ...).
