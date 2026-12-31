"""Pick the model with the best expected value: P(good answer) x what it is worth, minus its price."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .features import text_features
from .pricing import Catalog, Model, Usage
from .train import MODEL_PATH, predict

# What one fully correct answer is worth to the caller, in dollars.
POLICIES = {"economy": 0.002, "balanced": 0.10, "quality": 1.0}
PRIOR_WEIGHT = 20  # feedback votes needed before real traffic counts as much as the benchmark
CACHE_TTL_S = 300  # how long providers keep a prompt prefix warm
MIN_CACHEABLE = 1024

_TASKS = [
    (
        "code",
        r"```"
        r"|\b(python|javascript|typescript|sql|regex|function|stack ?trace|refactor|unit tests?|api endpoint|bug)\b",
    ),
    ("extraction", r"\b(extract|classify|categori[sz]e|label|tag|sentiment|parse|return (only )?json|as json)\b"),
    (
        "math",
        r"\\(frac|sqrt|sum|int)|\$[^$]+\$"
        r"|\b(solve|integral|probability|equation|how many|calculate|compute|percent\w*)\b",
    ),
    ("summary", r"\b(summari[sz]e|summary|tl;?dr|key points|action items|meeting notes)\b"),
    ("writing", r"\b(write|draft|rewrite|email|essay|story|blog|post|translate|slogan|tone)\b"),
    ("analysis", r"\b(analy[sz]e|compare|evaluate|trade-?offs?|strategy|recommend|root cause|assess|plan)\b"),
]
_TASKS = [(name, re.compile(p, re.I)) for name, p in _TASKS]


def task_type(text: str) -> str:
    """A label for reports and for grouping feedback. Routing itself uses the learned predictor."""
    return next((name for name, p in _TASKS if p.search(text)), "general")


@dataclass
class Request:
    """What routing needs to know about a call."""

    text: str
    input_tokens: int
    max_output: int | None = None
    tools: bool = False
    vision: bool = False
    forced_tool: bool = False  # the caller insists on a tool call
    conversation: str | None = None
    prefix_tokens: int = 0  # tokens already sent in earlier turns of this conversation


@dataclass
class Candidate:
    model: Model
    quality: float
    cost: float
    value: float
    output_tokens: int

    def as_dict(self) -> dict:
        return {
            "model": self.model.id,
            "expected_quality": round(self.quality, 4),
            "expected_cost_usd": round(self.cost, 8),
            "expected_value_usd": round(self.value, 8),
            "expected_output_tokens": self.output_tokens,
        }


@dataclass
class Decision:
    candidates: list[Candidate]  # best first
    task: str
    answer_value: float
    excluded: dict[str, str] = field(default_factory=dict)
    baseline_quality: float | None = None

    @property
    def best(self) -> Candidate:
        return self.candidates[0]


class NoModel(Exception):
    """No model in the catalogue can take this request."""

    def __init__(self, excluded: dict[str, str]):
        super().__init__("no model can serve this request")
        self.excluded = excluded


class Router:
    def __init__(self, catalog: Catalog, embed: Callable[[str], np.ndarray], predictor: Path = MODEL_PATH):
        self.catalog = catalog
        self.embed = embed
        with np.load(predictor) as z:
            self.params = {k: z[k] for k in z.files}
        profiles = self.params.pop("models").tolist()
        missing = {p for m in catalog.models.values() for p in m.profile} - set(profiles)
        if missing:
            raise ValueError(f"unknown quality profiles in catalogue: {sorted(missing)}")
        self._models = list(catalog.models.values())
        self._cols = [[profiles.index(p) for p in m.profile] for m in self._models]
        self._lift = np.array([m.lift for m in self._models])
        self._lock = threading.Lock()
        self.on_learn: Callable[[str, str, str, float, float], None] | None = None  # keeps what was learned
        self._votes: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])  # sum of errors, n
        self._length: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # actual, predicted tokens
        self._warm: OrderedDict[str, tuple[str, float]] = OrderedDict()  # conversation -> (model, time)

    # ---------------------------------------------------------------- learning from traffic

    def feedback(self, model: str, task: str, expected: float, actual: float) -> None:
        with self._lock:
            v = self._votes[model, task]
            v[0] += actual - expected
            v[1] += 1
            if self.on_learn:
                self.on_learn("votes", model, task, *v)

    def restore(self, rows: Iterable[tuple[str, str, str, float, float]]) -> None:
        """Load what earlier runs learned, so a restart does not start from the benchmark again."""
        known = {m.id for m in self._models}
        with self._lock:
            for kind, model, task, a, b in rows:
                if model not in known:
                    continue
                if kind == "votes":
                    self._votes[model, task] = [a, b]
                else:
                    self._length[model] = [a, b]

    def correction(self, model: str, task: str) -> float:
        total, n = self._votes.get((model, task), (0.0, 0.0))
        return total / (n + PRIOR_WEIGHT)

    def observe(
        self, model: str, predicted_base: float, actual: int, conversation: str | None, now: float | None = None
    ) -> None:
        """Learn how long this model's answers really are, and remember whose prompt cache is warm."""
        with self._lock:
            s = self._length[model]
            s[0], s[1] = s[0] * 0.99 + actual, s[1] * 0.99 + predicted_base
            if self.on_learn:
                self.on_learn("length", model, "", *s)
            if conversation:
                self._warm[conversation] = (model, time.time() if now is None else now)
                self._warm.move_to_end(conversation)
                while len(self._warm) > 50_000:
                    self._warm.popitem(last=False)

    def length_factor(self, model: Model) -> float:
        """Starts at the catalogue's assumption and moves to observed/predicted as usage comes in."""
        actual, predicted = self._length.get(model.id, (0.0, 0.0))
        prior = 2_000.0  # tokens of evidence the assumption is worth
        return (actual + prior * model.overhead) / (predicted + prior)

    # ---------------------------------------------------------------- deciding

    def _why_not(self, m: Model, r: Request, blocked: dict[str, str], only: set[str] | None) -> str | None:
        if only is not None and m.id not in only:
            return "not allowed for this key"
        if m.id in blocked:
            return blocked[m.id]
        if r.tools and not m.tools:
            return "no tool support"
        if r.forced_tool and not m.forced_tools:
            return "cannot be forced to call a tool"
        if r.vision and not m.vision:
            return "no image support"
        if r.input_tokens + (r.max_output or 1024) > m.context:
            return "context too small"
        return None

    def decide(
        self,
        r: Request,
        when: datetime,
        answer_value: float,
        *,
        blocked: dict[str, str] | None = None,
        only: Iterable[str] | None = None,
        vector: np.ndarray | None = None,
    ) -> Decision:
        task = task_type(r.text)
        allowed = set(only) if only is not None else None
        vector = self.embed(r.text) if vector is None else vector
        quality, tokens = predict(self.params, vector[None], text_features(r.text)[None])
        quality = np.array([quality[0, c].max() for c in self._cols]) + self._lift
        tokens = [tokens[0, c[0]] for c in self._cols]
        warm_model, warm_at = self._warm.get(r.conversation or "", (None, 0.0))
        if when.timestamp() - warm_at > CACHE_TTL_S:
            warm_model = None

        excluded, out = {}, []
        for m, q, t in zip(self._models, quality, tokens, strict=True):
            if reason := self._why_not(m, r, blocked or {}, allowed):
                excluded[m.id] = reason
                continue
            n_out = t * self.length_factor(m)
            if r.max_output:
                n_out = min(n_out, r.max_output)
            # Switching models mid-conversation throws away a warm prompt cache. Price that in.
            cached = r.prefix_tokens if m.id == warm_model and r.prefix_tokens >= MIN_CACHEABLE else 0
            usage = Usage(input=r.input_tokens - cached, output=int(n_out), cached_input=cached)
            cost = m.cost(usage, when)
            q = float(np.clip(q + self.correction(m.id, task), 0, 1))
            out.append(Candidate(m, q, cost, q * answer_value - cost, int(n_out)))
        if not out:
            raise NoModel(excluded)
        out.sort(key=lambda c: (-c.value, c.cost))
        base = self._models.index(self.catalog.models[self.catalog.baseline])
        base_q = float(np.clip(quality[base] + self.correction(self.catalog.baseline, task), 0, 1))
        return Decision(out, task, answer_value, excluded, base_q)

    def base_tokens(self, c: Candidate) -> float:
        """The predictor's token estimate before the length factor, for `observe`."""
        return max(c.output_tokens / self.length_factor(c.model), 1.0)
