import zlib
from pathlib import Path

import numpy as np
import pytest

from costrouter.cache import AnswerCache
from costrouter.gateway import Gateway
from costrouter.ledger import Ledger
from costrouter.pricing import Catalog, Usage
from costrouter.providers import ProviderError, Reply
from costrouter.router import Router

ROOT = Path(__file__).resolve().parents[1]


def fake_embed(text: str) -> np.ndarray:
    """Bag of hashed words: fast, offline, and similar texts still get similar vectors."""
    v = np.zeros(384, dtype=np.float32)
    for w in text.lower().replace("?", "").split():
        v[zlib.crc32(w.encode()) % 384] += 1
    return v / (np.linalg.norm(v) or 1)


class FakeProvider:
    """Answers with scripted texts or errors, per model, and remembers every call."""

    def __init__(self, script: dict | None = None, usage: Usage | None = None):
        self.script, self.calls, self.usage = script or {}, [], usage or Usage(input=100, output=50)

    def _next(self, model):
        self.calls.append(model.id)
        step = self.script.get(model.id, "ok")
        if isinstance(step, list):
            step = step.pop(0) if step else "ok"
        if isinstance(step, Exception):
            raise step
        return step

    async def complete(self, model, body):
        return Reply({"role": "assistant", "content": self._next(model)}, "stop", self.usage)

    async def stream(self, model, body):
        step = self._next(model)
        for w in step.split():
            if w == "<cut>":
                raise ProviderError("connection lost")
            yield {"content": w}
        yield Reply({"role": "assistant", "content": step}, "stop", self.usage)


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def catalog():
    return Catalog.load(ROOT / "config" / "models.yaml")


@pytest.fixture
def clock():
    return Clock(1_797_940_800.0)  # 2026-12-22 12:00 UTC


@pytest.fixture
def make(catalog, clock):
    def build(script=None, usage=None, ledger=None):
        provider = FakeProvider(script, usage)
        gateway = Gateway(
            catalog,
            Router(catalog, fake_embed),
            ledger or Ledger(),
            {m.provider: provider for m in catalog.models.values()},
            AnswerCache(),
            clock,
        )
        return gateway, provider

    return build


def ask(text="Explain how tides work", **more) -> dict:
    return {"messages": [{"role": "user", "content": text}], **more}
