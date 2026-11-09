import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")

# Providers whose chat-completions endpoint speaks the OpenAI wire format.
# Snowflake Cortex exposes it at
# https://<account>.snowflakecomputing.com/api/v2/cortex/v1.
_SUPPORTED_PROVIDERS = ("snowflake", "openrouter")


class LLMError(Exception):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


@dataclass
class ChatResult:
    content: dict[str, Any]
    raw_content: str
    model: str
    reasoning: str | None = None
    reasoning_details: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0


def assistant_message(content: str, reasoning_details: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "reasoning_details": reasoning_details,
    }


def _snowflake_base_url(settings: Settings) -> str:
    """Resolve the Cortex v1 base URL from an account identifier or host."""
    if settings.snowflake_base_url.strip():
        return settings.snowflake_base_url.strip().rstrip("/")

    account = settings.snowflake_account.strip().rstrip("/")
    if not account:
        raise LLMError(
            "SNOWFLAKE_ACCOUNT (or SNOWFLAKE_BASE_URL) is not configured"
        )

    if account.startswith(("http://", "https://")):
        url = account
    elif ".snowflakecomputing.com" in account:
        url = f"https://{account}"
    else:
        url = f"https://{account}.snowflakecomputing.com"

    if url.endswith("/api/v2/cortex/v1"):
        return url
    if url.endswith("/api/v2/cortex"):
        return f"{url}/v1"
    if url.endswith("/api/v2"):
        return f"{url}/cortex/v1"
    return f"{url}/api/v2/cortex/v1"


class LLMClient:
    """Small OpenAI-compatible client for Snowflake Cortex and OpenRouter.

    Both providers accept ``POST /chat/completions`` with the same request
    and response shape. Snowflake additionally needs a PAT (or JWT) and an
    ``X-Snowflake-Authorization-Token-Type`` header, and does not understand
    OpenRouter's ``reasoning`` request field or its ``reasoning_details``
    message extension.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._provider = self._settings.llm_provider.strip().lower()
        if self._provider not in _SUPPORTED_PROVIDERS:
            raise LLMError(
                f"Unsupported LLM_PROVIDER {self._settings.llm_provider!r}; "
                f"expected one of {', '.join(_SUPPORTED_PROVIDERS)}"
            )

        if self._provider == "snowflake":
            if not self._settings.snowflake_pat:
                raise LLMError("SNOWFLAKE_PAT is not configured")
            headers = {
                "Authorization": f"Bearer {self._settings.snowflake_pat}",
                "Content-Type": "application/json",
            }
            token_type = self._settings.snowflake_token_type.strip()
            if token_type:
                headers["X-Snowflake-Authorization-Token-Type"] = token_type
            base_url = _snowflake_base_url(self._settings)
            self._label = "Snowflake Cortex"
            self.fast_model = self._settings.snowflake_model
            self.reasoning_model = self._settings.snowflake_reasoning_model
            self._timeout = self._settings.snowflake_timeout_seconds
            self._reasoning_timeout = (
                self._settings.snowflake_reasoning_timeout_seconds
            )
        else:
            if not self._settings.openrouter_api_key:
                raise LLMError("OPENROUTER_API_KEY is not configured")
            headers = {
                "Authorization": f"Bearer {self._settings.openrouter_api_key}",
                "Content-Type": "application/json",
            }
            base_url = self._settings.openrouter_base_url
            self._label = "OpenRouter"
            self.fast_model = self._settings.openrouter_model
            self.reasoning_model = self._settings.openrouter_reasoning_model
            self._timeout = self._settings.openrouter_timeout_seconds
            self._reasoning_timeout = (
                self._settings.openrouter_reasoning_timeout_seconds
            )

        self._http = httpx.AsyncClient(base_url=base_url, headers=headers)

    @property
    def provider(self) -> str:
        return self._provider

    async def aclose(self) -> None:
        await self._http.aclose()

    @staticmethod
    def _describe(exc: Exception) -> str:
        return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__

    def _prepare_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if self._provider != "snowflake":
            return messages
        # `reasoning_details` is an OpenRouter extension; Cortex rejects
        # fields it does not know about.
        return [
            {key: value for key, value in message.items() if key != "reasoning_details"}
            for message in messages
        ]

    async def _post_with_retry(
        self, payload: dict[str, Any], http_timeout: httpx.Timeout
    ) -> httpx.Response:
        attempts = 2
        last_exc: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                return await self._http.post(
                    "/chat/completions", json=payload, timeout=http_timeout
                )
            except httpx.TimeoutException as exc:
                raise LLMTimeoutError(
                    f"{self._label} request timed out after {http_timeout.read}s"
                ) from exc
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt == attempts:
                    break
                logger.warning(
                    "transient %s transport error (%s); retrying",
                    self._label,
                    self._describe(exc),
                )
                await asyncio.sleep(0.5 * attempt)
        raise LLMError(
            f"{self._label} request failed after {attempts} attempts "
            f"({self._describe(last_exc)})"
        ) from last_exc

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        reasoning_enabled: bool = False,
        timeout: float | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._prepare_messages(messages),
        }
        if reasoning_enabled and self._provider == "openrouter":
            payload["reasoning"] = {"enabled": True}
        effective_timeout = timeout or self._timeout
        http_timeout = httpx.Timeout(effective_timeout, connect=10.0)
        started = time.monotonic()
        response = await self._post_with_retry(payload, http_timeout)
        if response.status_code != 200:
            raise LLMError(
                f"{self._label} returned HTTP {response.status_code}: "
                f"{response.text[:500]}"
            )
        try:
            body = response.json()
            message = body["choices"][0]["message"]
            raw_content = message["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMResponseError(
                f"Unexpected {self._label} response shape: {response.text[:500]}"
            ) from exc

        if isinstance(raw_content, list):
            # Some OpenAI-compatible providers return content parts.
            raw_content = "".join(
                part.get("text", "")
                for part in raw_content
                if isinstance(part, dict)
            )
        if not isinstance(raw_content, str):
            raise LLMResponseError(
                f"Unexpected {self._label} content type: {type(raw_content).__name__}"
            )

        return ChatResult(
            content=parse_json_object(raw_content),
            raw_content=raw_content,
            model=body.get("model", model),
            reasoning=message.get("reasoning"),
            reasoning_details=message.get("reasoning_details") or [],
            usage=body.get("usage") or {},
            latency_seconds=time.monotonic() - started,
        )

    async def chat_completion_with_reasoning(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, Any]] | None = None,
        follow_up: str | None = None,
    ) -> ChatResult:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(history or [])
        messages.append({"role": "user", "content": user_prompt})
        if follow_up is not None:
            messages.append({"role": "user", "content": follow_up})
        return await self.chat_completion(
            model=self.reasoning_model,
            messages=messages,
            reasoning_enabled=True,
            timeout=self._reasoning_timeout,
        )


def parse_json_object(raw: str) -> dict[str, Any]:
    text = _FENCE_RE.sub("", raw.strip()).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Model did not return valid JSON: {raw[:300]}") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError(f"Expected a JSON object, got {type(parsed).__name__}")
    return parsed


_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
