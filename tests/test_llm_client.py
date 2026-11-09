import json

import httpx
import pytest

from app.config import Settings
from app.services.llm import (
    LLMClient,
    LLMError,
    _snowflake_base_url,
    assistant_message,
)


def _settings(**overrides) -> Settings:
    values = {
        "database_url": "sqlite+aiosqlite:///./test.db",
        "jwt_secret": "test",
        "llm_provider": "snowflake",
        "snowflake_account": "myorg-myaccount",
        "snowflake_pat": "pat-123",
    }
    values.update(overrides)
    return Settings(**values)


def _completion_response(content: str = '{"groups": [], "confidence": 0.5}') -> dict:
    return {
        "model": "test-model",
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


async def _swap_transport(client: LLMClient, handler) -> None:
    """Replace the client's transport with an in-memory mock."""
    headers = dict(client._http.headers)
    base_url = str(client._http.base_url)
    await client._http.aclose()
    client._http = httpx.AsyncClient(
        base_url=base_url,
        headers=headers,
        transport=httpx.MockTransport(handler),
    )


def test_snowflake_base_url_from_account_identifier():
    assert (
        _snowflake_base_url(_settings())
        == "https://myorg-myaccount.snowflakecomputing.com/api/v2/cortex/v1"
    )


def test_snowflake_base_url_accepts_host_and_full_url():
    assert (
        _snowflake_base_url(
            _settings(snowflake_account="myorg-myaccount.snowflakecomputing.com")
        )
        == "https://myorg-myaccount.snowflakecomputing.com/api/v2/cortex/v1"
    )
    assert (
        _snowflake_base_url(
            _settings(
                snowflake_base_url="https://example.com/api/v2/cortex/v1/"
            )
        )
        == "https://example.com/api/v2/cortex/v1"
    )


def test_snowflake_requires_pat():
    with pytest.raises(LLMError, match="SNOWFLAKE_PAT"):
        LLMClient(_settings(snowflake_pat=""))


def test_unknown_provider_is_rejected():
    with pytest.raises(LLMError, match="Unsupported LLM_PROVIDER"):
        LLMClient(_settings(llm_provider="bogus"))


@pytest.mark.asyncio
async def test_snowflake_payload_drops_openrouter_extensions():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["url"] = str(request.url)
        captured["token_type"] = request.headers.get(
            "x-snowflake-authorization-token-type"
        )
        return httpx.Response(200, json=_completion_response())

    client = LLMClient(_settings())
    assert client.fast_model == "claude-haiku-4-5"
    await _swap_transport(client, handler)

    try:
        result = await client.chat_completion(
            model=client.fast_model,
            messages=[
                {"role": "system", "content": "system"},
                {"role": "user", "content": "diff"},
                assistant_message("prior", [{"type": "reasoning.text"}]),
                {"role": "user", "content": "follow up"},
            ],
            reasoning_enabled=True,
        )
    finally:
        await client.aclose()

    body = captured["body"]
    assert "reasoning" not in body
    assert all("reasoning_details" not in m for m in body["messages"])
    assert captured["token_type"] == "PROGRAMMATIC_ACCESS_TOKEN"
    assert (
        captured["url"]
        == "https://myorg-myaccount.snowflakecomputing.com/api/v2/cortex/v1/chat/completions"
    )
    assert result.content == {"groups": [], "confidence": 0.5}


@pytest.mark.asyncio
async def test_openrouter_payload_keeps_reasoning():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "message": {
                            "content": '{"groups": [], "confidence": 0.5}',
                            "reasoning_details": [{"type": "reasoning.text"}],
                        }
                    }
                ],
            },
        )

    client = LLMClient(
        _settings(llm_provider="openrouter", openrouter_api_key="sk-test")
    )
    await _swap_transport(client, handler)

    try:
        result = await client.chat_completion(
            model=client.fast_model,
            messages=[
                {"role": "system", "content": "system"},
                {"role": "user", "content": "diff"},
                assistant_message("prior", [{"type": "reasoning.text"}]),
            ],
            reasoning_enabled=True,
        )
    finally:
        await client.aclose()

    body = captured["body"]
    assert body["reasoning"] == {"enabled": True}
    assert body["messages"][2]["reasoning_details"] == [{"type": "reasoning.text"}]
    assert result.reasoning_details == [{"type": "reasoning.text"}]
