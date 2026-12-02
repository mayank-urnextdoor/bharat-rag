"""Minimal FastAPI app: ``POST /ask`` and ``GET /health``.

Run with ``bharat-rag serve`` (needs the ``api`` extra).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from bharat_rag.index import DEFAULT_INDEX_DIR, Index
from bharat_rag.llm import AnthropicProvider, LLMError, LLMProvider, has_anthropic_credentials
from bharat_rag.pipeline import RAGPipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=20)
    retrieve_only: bool = False

    @field_validator("question")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class UTF8JSONResponse(JSONResponse):
    """JSON with an explicit charset.

    Without ``charset=utf-8`` some clients (Windows PowerShell 5.1's
    ``Invoke-RestMethod``) decode the body as Latin-1 and garble Devanagari.
    """

    media_type = "application/json; charset=utf-8"


def _default_llm_factory() -> LLMProvider | None:
    return AnthropicProvider() if has_anthropic_credentials() else None


def create_app(
    index_dir: Path = DEFAULT_INDEX_DIR,
    *,
    llm_factory: Callable[[], LLMProvider | None] = _default_llm_factory,
) -> FastAPI:
    index = Index.load(index_dir)
    pipeline = RAGPipeline(index.retriever(), llm_factory())
    app = FastAPI(title="bharat-rag", version="0.1.0", default_response_class=UTF8JSONResponse)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "chunks": len(index.chunks),
            "dense": pipeline.retriever.dense is not None,
            "llm": pipeline.llm is not None,
        }

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        if not req.retrieve_only and pipeline.llm is None:
            raise HTTPException(
                status_code=503,
                detail="No LLM configured (set ANTHROPIC_API_KEY) - use retrieve_only=true.",
            )
        try:
            answer = pipeline.ask(req.question, k=req.k, retrieve_only=req.retrieve_only)
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return answer.to_dict()

    return app
