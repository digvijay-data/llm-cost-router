"""Adapters against fake HTTP servers that speak each provider's wire format."""

import asyncio
import json

import anthropic
import httpx
import httpx2
import pytest
from conftest import ask

from costrouter.pricing import Usage
from costrouter.providers import Anthropic, OpenAICompatible, ProviderError, Reply


def openai(handler, **kw):
    return OpenAICompatible("https://x.test/v1", "k", transport=httpx.MockTransport(handler), **kw)


def claude(handler):
    client = anthropic.AsyncAnthropic(
        api_key="k",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return Anthropic(client)


def test_openai_request_and_cached_usage(catalog):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content), path=request.url.path, auth=request.headers["authorization"])
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 9, "prompt_tokens_details": {"cached_tokens": 60}},
            },
        )

    body = ask(temperature=0.2, max_tokens=50) | {"_prompt_tokens": 5}
    p = openai(handler, cap_field="max_completion_tokens")
    r = asyncio.run(p.complete(catalog.models["gpt-6-luna"], body))
    assert r.usage == Usage(input=40, output=9, cached_input=60) and r.text == "hi"
    assert seen["path"] == "/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["max_completion_tokens"] == 50 and "temperature" not in seen and "_prompt_tokens" not in seen


@pytest.mark.parametrize("status,retryable", [(400, False), (429, True), (500, True), (401, True)])
def test_openai_errors(catalog, status, retryable):
    with pytest.raises(ProviderError) as e:
        asyncio.run(openai(lambda r: httpx.Response(status, text="no")).complete(catalog.models["gpt-6-luna"], ask()))
    assert e.value.retryable == retryable


def test_openai_stream(catalog):
    lines = [
        {"choices": [{"delta": {"role": "assistant", "content": "he"}}]},
        {"choices": [{"delta": {"content": "y"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
    ]
    text = "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"

    async def go():
        p = openai(lambda r: httpx.Response(200, text=text))
        return [x async for x in p.stream(catalog.models["deepseek-flash"], ask())]

    *deltas, last = asyncio.run(go())
    assert "".join(d["content"] for d in deltas) == "hey"
    assert isinstance(last, Reply) and last.usage == Usage(input=7, output=2) and last.text == "hey"


def message(stop="end_turn", content=None):
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": {
            "input_tokens": 10,
            "output_tokens": 20,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 40,
        },
        "content": content or [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "42"}],
    }


def test_claude_request_and_thinking_blocks(catalog):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx2.Response(200, json=message())

    body = ask(
        max_tokens=50,
        temperature=0.5,
        response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
    )
    body["messages"].insert(0, {"role": "system", "content": "Be brief"})
    r = asyncio.run(claude(handler).complete(catalog.models["claude-haiku-5-5"], body))
    assert r.text == "42" and r.usage == Usage(10, 20, 30, 40) and r.finish == "stop"
    assert seen["system"] == "Be brief" and [m["role"] for m in seen["messages"]] == ["user"]
    assert "temperature" not in seen and seen["max_tokens"] > 50
    assert seen["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}


def test_claude_refusal_is_returned_not_routed_around(catalog):
    p = claude(lambda r: httpx2.Response(200, json=message("refusal", [{"type": "text", "text": ""}])))
    assert asyncio.run(p.complete(catalog.models["claude-haiku-5-5"], ask())).finish == "content_filter"


@pytest.mark.parametrize("status,retryable", [(400, False), (429, True), (529, True)])
def test_claude_errors(catalog, status, retryable):
    p = claude(lambda r: httpx2.Response(status, json={"type": "error", "error": {"type": "x", "message": "no"}}))
    with pytest.raises(ProviderError) as e:
        asyncio.run(p.complete(catalog.models["claude-haiku-5-5"], ask()))
    assert (e.value.retryable, e.value.status) == (retryable, status)
