"""Pluggable LLM clients. Ollama is the default; any object with the same two
methods (see :class:`LLM`) can be passed instead."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol, TypeVar, runtime_checkable

import httpx
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class LLM(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        """Plain text completion."""
        ...

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None) -> T:
        """Completion parsed and validated against a pydantic model."""
        ...


class LLMError(RuntimeError):
    pass


def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": system}] if system else []
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _parse(raw: str, schema: type[T]) -> T:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    return schema.model_validate_json(text)


class OllamaLLM:
    """Chat completions from Ollama's ``/api/chat``.

    ``generate_json`` passes the pydantic JSON schema as Ollama's ``format``
    (structured outputs), validates the reply and retries ``retries`` times
    on invalid JSON.
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        *,
        host: str = "http://localhost:11434",
        timeout: float = 180.0,
        retries: int = 1,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.retries = retries
        self._client = client or httpx.Client(timeout=timeout)

    def _chat(self, messages: list[dict[str, str]], options: dict[str, Any], fmt: Any) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if fmt is not None:
            body["format"] = fmt
        resp = self._client.post(f"{self.host}/api/chat", json=body)
        resp.raise_for_status()
        return str(resp.json()["message"]["content"])

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        options: dict[str, Any] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        return self._chat(_messages(prompt, system), options, None)

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None) -> T:
        last: Exception | None = None
        for _ in range(self.retries + 1):
            raw = self._chat(
                _messages(prompt, system), {"temperature": 0.0}, schema.model_json_schema()
            )
            try:
                return _parse(raw, schema)
            except ValidationError as exc:
                last = exc
                logger.debug("Invalid JSON from %s: %s", self.model, raw[:200])
        raise LLMError(f"{self.model} did not return valid {schema.__name__}") from last


class OpenAICompatibleLLM:
    """Any server with an OpenAI-style ``/v1/chat/completions`` endpoint
    (llama.cpp server, LM Studio, vLLM, Ollama's ``/v1``, hosted APIs).

    ``generate_json`` requests ``response_format`` = ``json_schema``.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        timeout: float = 180.0,
        retries: int = 1,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout, headers=headers)

    def _complete(self, body: dict[str, Any]) -> str:
        resp = self._client.post(f"{self.base_url}/chat/completions", json=body)
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": _messages(prompt, system),
            "temperature": temperature,
        }
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        return self._complete(body)

    def generate_json(self, prompt: str, schema: type[T], *, system: str | None = None) -> T:
        body = {
            "model": self.model,
            "messages": _messages(prompt, system),
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
        }
        last: Exception | None = None
        for _ in range(self.retries + 1):
            raw = self._complete(body)
            try:
                return _parse(raw, schema)
            except (ValidationError, json.JSONDecodeError) as exc:
                last = exc
        raise LLMError(f"{self.model} did not return valid {schema.__name__}") from last
