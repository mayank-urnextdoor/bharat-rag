"""LLM providers behind a small interface. Only Anthropic is implemented."""

from __future__ import annotations

import os
from typing import Any, Protocol

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLMError(RuntimeError):
    pass


class LLMProvider(Protocol):
    """Anything that turns (system, user) text into an answer string."""

    name: str

    def complete(self, system: str, user: str) -> str: ...


def has_anthropic_credentials() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


class AnthropicProvider:
    """Claude via the official Anthropic SDK.

    * ``effort="low"`` keeps latency and cost down; grounded Q&A over a handful
      of excerpts rarely benefits from deeper thinking. Raise it if needed.
    * Server-side refusal fallback is enabled (``fallbacks="default"``) so a
      false-positive policy decline is retried on the API's default fallback
      model instead of failing the request. Pass ``fallbacks=False`` to disable.
    """

    name = "anthropic"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        max_tokens: int = 4096,
        effort: str = "low",
        fallbacks: bool = True,
        client: Any = None,
    ) -> None:
        if client is None:
            from anthropic import Anthropic

            client = Anthropic()
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.fallbacks = fallbacks

    def complete(self, system: str, user: str) -> str:
        import anthropic

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {"effort": self.effort},
        }
        try:
            if self.fallbacks:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                )
            else:
                response = self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError as exc:
            raise LLMError("Anthropic authentication failed; check ANTHROPIC_API_KEY.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Anthropic rate limit hit; retry later.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API.") from exc

        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        text = "".join(block.text for block in response.content if block.type == "text").strip()
        if not text:
            raise LLMError(f"Empty response (stop_reason={response.stop_reason}).")
        return text
