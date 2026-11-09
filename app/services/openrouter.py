"""Deprecated import path — use :mod:`app.services.llm`.

Kept so older integrations that imported the OpenRouter-named symbols keep
working after the provider-neutral client was introduced.
"""

from app.services.llm import (  # noqa: F401
    ChatResult,
    LLMClient,
    LLMError,
    LLMResponseError,
    LLMTimeoutError,
    assistant_message,
    get_llm_client,
    parse_json_object,
)

OpenRouterClient = LLMClient
OpenRouterError = LLMError
OpenRouterTimeoutError = LLMTimeoutError
OpenRouterResponseError = LLMResponseError
get_openrouter_client = get_llm_client
