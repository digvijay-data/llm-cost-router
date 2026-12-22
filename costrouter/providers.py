"""Provider adapters. Input and output follow the OpenAI chat format, whatever the provider speaks."""

from __future__ import annotations

import asyncio
import json
import os
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx

from .pricing import Model, Usage

THINKING_ROOM = 4096  # Claude counts thinking against max_tokens, so a small cap could leave no answer
PASS = ("temperature", "top_p", "stop", "seed", "response_format", "tools", "tool_choice", "parallel_tool_calls")


class ProviderError(Exception):
    """`retryable` is False when another model would reject the same request too."""

    def __init__(self, message: str, *, retryable: bool = True, status: int = 502):
        super().__init__(message)
        self.retryable, self.status = retryable, status


@dataclass
class Reply:
    message: dict
    finish: str
    usage: Usage
    extra: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.message.get("content") or ""


def flat_text(content: str | list | None) -> str:
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


class OpenAICompatible:
    """OpenAI, DeepSeek, Gemini's OpenAI endpoint, and local servers (Docker Model Runner, Ollama, vLLM)."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        *,
        cap_field: str = "max_tokens",
        timeout: float = 120,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._cap_field = cap_field
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            transport=transport,
            timeout=httpx.Timeout(timeout, connect=5),
        )

    def _body(self, model: Model, body: dict, stream: bool) -> dict:
        out = {"model": model.upstream, "messages": body["messages"]}
        out |= {k: body[k] for k in PASS if body.get(k) is not None and k not in model.drop_params}
        if cap := body.get("max_completion_tokens") or body.get("max_tokens"):
            out[self._cap_field] = cap
        if stream:
            out |= {"stream": True, "stream_options": {"include_usage": True}}
        return out

    @staticmethod
    def _usage(raw: dict | None) -> Usage:
        raw = raw or {}
        details = raw.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or raw.get("prompt_cache_hit_tokens") or 0
        written = details.get("cache_write_tokens") or 0
        return Usage(
            input=max(raw.get("prompt_tokens", 0) - cached - written, 0),
            output=raw.get("completion_tokens", 0),
            cached_input=cached,
            cache_write=written,
        )

    @staticmethod
    def _raise(status: int, text: str) -> None:
        # 401/403/404 are this provider's configuration problem: another provider can still answer.
        retryable = status not in (400, 413, 422)
        raise ProviderError(f"HTTP {status}: {text[:300]}", retryable=retryable, status=status)

    async def complete(self, model: Model, body: dict) -> Reply:
        try:
            r = await self._http.post("chat/completions", json=self._body(model, body, False))
        except httpx.HTTPError as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        if r.status_code >= 400:
            self._raise(r.status_code, r.text)
        try:
            data = r.json()
            choice = data["choices"][0]
            return Reply(choice["message"], choice.get("finish_reason") or "stop", self._usage(data.get("usage")))
        except (ValueError, KeyError, IndexError) as e:
            raise ProviderError(f"unreadable response: {e!r}") from e

    async def stream(self, model: Model, body: dict) -> AsyncIterator[dict | Reply]:
        parts, finish, usage = [], "stop", None
        try:
            async with self._http.stream("POST", "chat/completions", json=self._body(model, body, True)) as r:
                if r.status_code >= 400:
                    self._raise(r.status_code, (await r.aread()).decode(errors="replace"))
                async for line in r.aiter_lines():
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    data = json.loads(line[5:])
                    usage = data.get("usage") or usage
                    for choice in data.get("choices", [])[:1]:
                        finish = choice.get("finish_reason") or finish
                        if delta := {k: v for k, v in (choice.get("delta") or {}).items() if v}:
                            parts.append(delta.get("content") or "")
                            yield delta
        except httpx.HTTPError as e:
            raise ProviderError(f"{type(e).__name__}: {e}") from e
        except ValueError as e:
            raise ProviderError(f"unreadable stream: {e}") from e
        yield Reply({"role": "assistant", "content": "".join(parts)}, finish, self._usage(usage))


class Anthropic:
    """Claude through the official SDK. Text and structured output; tool calls go to other providers."""

    FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "refusal": "content_filter"}

    def __init__(self, client=None):
        import anthropic

        self._sdk = anthropic
        self._client = client or anthropic.AsyncAnthropic(max_retries=1, timeout=120.0)

    def _args(self, model: Model, body: dict) -> dict:
        system = [flat_text(m["content"]) for m in body["messages"] if m["role"] in ("system", "developer")]
        fmt, config = body.get("response_format") or {}, {}
        if model.effort:
            config["effort"] = model.effort
        if fmt.get("type") == "json_schema":
            config["format"] = {"type": "json_schema", "schema": fmt["json_schema"]["schema"]}
        elif fmt.get("type") == "json_object":
            system.append("Reply with one valid JSON object and nothing else.")
        cap = body.get("max_completion_tokens") or body.get("max_tokens")
        args = {
            "model": model.upstream,
            "max_tokens": cap + THINKING_ROOM if cap else 16_000,
            "messages": [
                {"role": m["role"], "content": flat_text(m["content"])}
                for m in body["messages"]
                if m["role"] in ("user", "assistant")
            ],
            "cache_control": {"type": "ephemeral"},
        }
        if system:
            args["system"] = "\n\n".join(system)
        if config:
            args["output_config"] = config
        if stop := body.get("stop"):
            args["stop_sequences"] = [stop] if isinstance(stop, str) else stop
        return args

    def _error(self, e: Exception) -> ProviderError:
        if isinstance(e, self._sdk.BadRequestError):
            return ProviderError(str(e), retryable=False, status=400)
        if isinstance(e, self._sdk.RateLimitError):
            return ProviderError(str(e), status=429)
        if isinstance(e, self._sdk.APIStatusError):
            return ProviderError(str(e), status=e.status_code)
        return ProviderError(f"{type(e).__name__}: {e}")

    def _reply(self, msg) -> Reply:
        if msg.stop_reason == "schema_enforcement_failed":
            raise ProviderError("the answer did not match the JSON schema")
        text = "".join(b.text for b in msg.content if b.type == "text")
        u = msg.usage
        usage = Usage(
            input=u.input_tokens,
            output=u.output_tokens,
            cached_input=u.cache_read_input_tokens or 0,
            cache_write=u.cache_creation_input_tokens or 0,
        )
        return Reply({"role": "assistant", "content": text}, self.FINISH.get(msg.stop_reason, "stop"), usage)

    async def complete(self, model: Model, body: dict) -> Reply:
        try:
            return self._reply(await self._client.messages.create(**self._args(model, body)))
        except self._sdk.AnthropicError as e:
            raise self._error(e) from e

    async def stream(self, model: Model, body: dict) -> AsyncIterator[dict | Reply]:
        try:
            async with self._client.messages.stream(**self._args(model, body)) as s:
                async for text in s.text_stream:
                    yield {"content": text}
                final = await s.get_final_message()
        except self._sdk.AnthropicError as e:
            raise self._error(e) from e
        yield self._reply(final)


class Simulated:
    """Stands in for every provider in demo mode: right token counts and prices, placeholder text."""

    def __init__(self, seed: int = 7, delay: float = 0.0):
        self.rng, self.delay = random.Random(seed), delay
        self.down: set[str] = set()  # providers to fail, for outage drills

    async def complete(self, model: Model, body: dict) -> Reply:
        await asyncio.sleep(self.delay)
        if model.provider in self.down:
            raise ProviderError(f"{model.provider} is down (simulated)", status=503)
        expected = body.get("_expected_output", 200)
        output = max(int(expected * self.rng.lognormvariate(0, 0.25)), 1)
        if cap := body.get("max_completion_tokens") or body.get("max_tokens"):
            output = min(output, cap)
        cached = body.get("_cached", 0)
        prompt = body.get("_prompt_tokens", 50)
        text = f"[simulated answer from {model.id}] Add provider API keys to get real answers."
        if (body.get("response_format") or {}).get("type") in ("json_object", "json_schema"):
            text = json.dumps({"simulated": True, "model": model.id})
        return Reply(
            {"role": "assistant", "content": text},
            "stop",
            Usage(input=prompt - cached, output=output, cached_input=cached),
        )

    async def stream(self, model: Model, body: dict) -> AsyncIterator[dict | Reply]:
        reply = await self.complete(model, body)
        for word in reply.text.split(" "):
            yield {"content": word + " "}
        yield reply


def from_env(env: dict[str, str] | None = None) -> dict[str, object]:
    """Adapters for every provider that has credentials. The others are simply not routed to."""
    env = os.environ if env is None else env
    out: dict[str, object] = {}
    if key := env.get("OPENAI_API_KEY"):
        out["openai"] = OpenAICompatible("https://api.openai.com/v1", key, cap_field="max_completion_tokens")
    if key := env.get("GEMINI_API_KEY"):
        out["google"] = OpenAICompatible("https://generativelanguage.googleapis.com/v1beta/openai", key)
    if key := env.get("DEEPSEEK_API_KEY"):
        out["deepseek"] = OpenAICompatible("https://api.deepseek.com", key)
    if env.get("ANTHROPIC_API_KEY"):
        out["anthropic"] = Anthropic()
    if url := env.get("LOCAL_BASE_URL"):
        out["local"] = OpenAICompatible(url, env.get("LOCAL_API_KEY"), timeout=300)
    return out
