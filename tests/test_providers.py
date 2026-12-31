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


WEATHER = {
    "type": "function",
    "function": {
        "name": "weather",
        "description": "Weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def test_claude_tool_calls_there_and_back(catalog):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        use = {"type": "tool_use", "id": "t3", "name": "weather", "input": {"city": "Pune"}}
        return httpx2.Response(200, json=message("tool_use", [use]))

    def call(i, city):
        return {"id": i, "type": "function", "function": {"name": "weather", "arguments": json.dumps({"city": city})}}

    body = {
        "tools": [WEATHER],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "messages": [
            {"role": "user", "content": "Compare Delhi and Goa"},
            {"role": "assistant", "content": None, "tool_calls": [call("t1", "Delhi"), call("t2", "Goa")]},
            {"role": "tool", "tool_call_id": "t1", "content": "31 C"},
            {"role": "tool", "tool_call_id": "t2", "content": "29 C"},
            {"role": "user", "content": "And Pune?"},
        ],
    }
    r = asyncio.run(claude(handler).complete(catalog.models["claude-haiku-5-5"], body))
    assert r.finish == "tool_calls" and r.message["content"] is None
    assert json.loads(r.message["tool_calls"][0]["function"]["arguments"]) == {"city": "Pune"}
    assert seen["tools"][0]["input_schema"]["required"] == ["city"]
    assert seen["tool_choice"] == {"type": "any", "disable_parallel_tool_use": True}
    _, asked, results, _ = seen["messages"]
    assert [b["input"]["city"] for b in asked["content"]] == ["Delhi", "Goa"]
    # Both results must come back in one message, or Claude stops making parallel calls.
    assert [b["tool_use_id"] for b in results["content"]] == ["t1", "t2"]


def test_claude_images_and_malformed_input(catalog):
    seen, model = {}, catalog.models["claude-opus-5-6"]

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx2.Response(200, json=message())

    def picture(url):
        return ask([{"type": "text", "text": "What is this?"}, {"type": "image_url", "image_url": {"url": url}}])

    asyncio.run(claude(handler).complete(model, picture("data:image/png;base64,QUJD")))
    source = seen["messages"][0]["content"][1]["source"]
    assert source == {"type": "base64", "media_type": "image/png", "data": "QUJD"}
    asyncio.run(claude(handler).complete(model, picture("https://x.test/a.png")))
    assert seen["messages"][0]["content"][1]["source"] == {"type": "url", "url": "https://x.test/a.png"}
    for bad in (picture("data:image/png,raw"), ask() | {"tools": [{"type": "function"}]}):
        with pytest.raises(ProviderError) as e:
            asyncio.run(claude(handler).complete(model, bad))
        assert not e.value.retryable


def test_claude_streams_tool_calls(catalog):
    events = [
        {"type": "message_start", "message": message() | {"content": [], "stop_reason": None}},
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "t1", "name": "weather", "input": {}},
        },
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"city":'}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '"Goa"}'}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 9},
        },
        {"type": "message_stop"},
    ]
    text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)

    async def go():
        p = claude(lambda r: httpx2.Response(200, text=text, headers={"content-type": "text/event-stream"}))
        return [x async for x in p.stream(catalog.models["claude-haiku-5-5"], ask(tools=[WEATHER]))]

    delta, last = asyncio.run(go())
    assert delta["tool_calls"][0]["index"] == 0 and delta["tool_calls"][0]["function"]["arguments"] == '{"city": "Goa"}'
    assert last.finish == "tool_calls"
