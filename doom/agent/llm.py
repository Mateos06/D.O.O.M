"""Provider-agnostic LLM layer.

The app must work with no LLM at all (``DOOM_LLM_PROVIDER=none``, the default). When a
provider is configured, it is only ever asked for small JSON answers (a task guess, a
rewording of text we already wrote) and every answer is validated by the caller.

Rules (see AGENTS.md):
- Provider SDKs are imported lazily, inside their adapter, never at module top level.
- Only metadata and aggregated results are sent, never raw rows.
- Any failure raises ``LLMError``; callers fall back to the deterministic path.

Adding a provider: write a class with ``name`` and ``complete_json`` and register it in
``_ADAPTERS``. The adapter reads its own API-key environment variable.
"""

from __future__ import annotations

import json
from typing import Any, Protocol

from doom.config import Settings, get_settings


class LLMError(Exception):
    """The LLM call failed or returned something unusable. Callers fall back."""


class LLMClient(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return a JSON object that matches ``schema``, or raise LLMError."""
        ...


class AnthropicClient:
    """Claude through the official ``anthropic`` SDK.

    Credentials come from the SDK's usual chain (``ANTHROPIC_API_KEY`` or an
    ``ant auth login`` profile). Uses structured outputs so the reply is valid JSON, and
    server-side refusal fallbacks so a declined request is retried on another model.
    """

    name = "anthropic"
    DEFAULT_MODEL = "claude-opus-5-5"
    _FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str | None = None, client: Any = None) -> None:
        self.model = model or self.DEFAULT_MODEL
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise LLMError(
                    "The 'anthropic' package is not installed. "
                    "Run: python -m pip install -r requirements-llm.txt"
                ) from exc
            client = anthropic.Anthropic()
        self._client = client

    def complete_json(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._client.beta.messages.create(
                model=self.model,
                max_tokens=4096,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": schema},
                },
                betas=[self._FALLBACK_BETA],
                fallbacks="default",
            )
        except Exception as exc:  # network, auth, rate limit, bad request: all fall back
            raise LLMError(f"Claude request failed: {type(exc).__name__}: {exc}") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            raise LLMError("Claude declined this request.")
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise LLMError("Claude's answer was cut off.")
        text = next((b.text for b in response.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            raise LLMError("Claude returned no text.")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("Claude returned invalid JSON.") from exc
        if not isinstance(data, dict):
            raise LLMError("Claude returned JSON that is not an object.")
        return data


_ADAPTERS: dict[str, type] = {
    "anthropic": AnthropicClient,
    # Teammates: add your provider here, e.g. "openai": OpenAIClient, "ollama": OllamaClient.
}


def available_providers() -> list[str]:
    return ["none", *_ADAPTERS]


def get_llm(settings: Settings | None = None) -> tuple[LLMClient | None, str | None]:
    """Return ``(client, problem)``.

    ``client`` is None when no provider is configured or it cannot start; ``problem`` then
    says why (None simply means "LLM off by choice"). Never raises.
    """
    settings = settings or get_settings()
    if not settings.llm_enabled:
        return None, None
    adapter = _ADAPTERS.get(settings.llm_provider)
    if adapter is None:
        return None, (
            f"Unknown DOOM_LLM_PROVIDER {settings.llm_provider!r}. "
            f"Available: {', '.join(available_providers())}. Running without an LLM."
        )
    try:
        return adapter(model=settings.llm_model), None
    except LLMError as exc:
        return None, f"{exc} Running without an LLM."
    except Exception as exc:  # e.g. missing credentials raised by an SDK constructor
        return None, f"Could not start {settings.llm_provider}: {exc}. Running without an LLM."
