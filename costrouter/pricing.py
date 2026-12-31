"""Model catalogue with prices that change by date, time of day and prompt length."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import yaml

RATES = ("input", "output", "cached_input", "cache_write")


@dataclass(frozen=True)
class Usage:
    """Token counts. `input` excludes tokens read from or written to the provider's prompt cache."""

    input: int = 0
    output: int = 0
    cached_input: int = 0
    cache_write: int = 0

    @property
    def prompt(self) -> int:
        return self.input + self.cached_input + self.cache_write


@dataclass(frozen=True)
class PriceRule:
    start: date
    rates: dict[str, float]
    long_prompt: dict | None = None
    peak: dict | None = None

    def rates_at(self, when: datetime, prompt_tokens: int) -> dict[str, float]:
        rates = self.rates
        if self.long_prompt and prompt_tokens > self.long_prompt["above"]:
            rates = _rates(self.long_prompt)
        if self.peak and self._is_peak(when):
            rates = {k: v * self.peak["multiplier"] for k, v in rates.items()}
        return rates

    def _is_peak(self, when: datetime) -> bool:
        when = when.astimezone(UTC)
        if self.peak.get("weekdays_only") and when.weekday() >= 5:
            return False
        return any(a <= when.hour < b for a, b in self.peak["utc_hours"])


def _rates(raw: dict) -> dict[str, float]:
    """Missing cache rates fall back to the plain input rate."""
    return {k: float(raw.get(k, raw["input"])) for k in RATES}


@dataclass(frozen=True)
class Model:
    id: str
    provider: str
    profile: tuple[str, ...]
    prices: tuple[PriceRule, ...]
    upstream: str
    lift: float = 0.0
    overhead: float = 1.0
    context: int = 128_000
    tools: bool = False
    vision: bool = False
    forced_tools: bool = True  # accepts tool_choice "required" or a named tool
    effort: str | None = None
    drop_params: tuple[str, ...] = ()

    @property
    def local(self) -> bool:
        return self.provider == "local"

    def rule(self, when: datetime) -> PriceRule:
        today = when.astimezone(UTC).date()
        active = [r for r in self.prices if r.start <= today]
        return active[-1] if active else self.prices[0]

    def cost(self, usage: Usage, when: datetime) -> float:
        rates = self.rule(when).rates_at(when, usage.prompt)
        return sum(getattr(usage, k) * rates[k] for k in RATES) / 1e6


@dataclass
class Catalog:
    models: dict[str, Model]
    baseline: str
    path: str = field(default="", compare=False)

    @classmethod
    def load(cls, path: str | Path) -> Catalog:
        raw = yaml.safe_load(Path(path).read_text())
        models = {}
        for m in raw["models"]:
            m = dict(m)
            rules = tuple(
                sorted(
                    (
                        PriceRule(p.get("from", date.min), _rates(p), p.get("long_prompt"), p.get("peak"))
                        for p in m.pop("prices")
                    ),
                    key=lambda r: r.start,
                )
            )
            m.setdefault("upstream", m["id"])
            m["profile"] = (m["profile"],) if isinstance(m["profile"], str) else tuple(m["profile"])
            m["drop_params"] = tuple(m.get("drop_params", ()))
            if m["id"] in models:
                raise ValueError(f"duplicate model {m['id']}")
            models[m["id"]] = Model(prices=rules, **m)
        if raw["baseline"] not in models:
            raise ValueError(f"baseline {raw['baseline']!r} is not in the catalogue")
        return cls(models, raw["baseline"], str(path))

    def upcoming(self, when: datetime) -> list[dict]:
        """Price changes already announced but not in force yet."""
        out = []
        for m in self.models.values():
            now = m.rule(when)
            for r in m.prices:
                if r.start > when.astimezone(UTC).date():
                    out.append({"model": m.id, "from": r.start.isoformat(), "now": now.rates, "then": r.rates})
        return out
