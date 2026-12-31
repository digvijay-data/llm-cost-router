"""One request, start to finish: cache, budget, routing, calling with fallback, checking, accounting."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import jsonschema
import numpy as np

from .cache import AnswerCache, cacheable, personal, scope_key
from .ledger import Budget, BudgetExceeded, BudgetState, Ledger
from .pricing import Catalog, Usage
from .providers import ProviderError, Reply, flat_text, indexed
from .router import MIN_CACHEABLE, POLICIES, Candidate, Decision, Request, Router, task_type

MAX_ATTEMPTS = 3
AUTO = "auto"


class BadRequest(Exception):
    pass


class AllFailed(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class Team:
    name: str
    answer_value: float = POLICIES["balanced"]
    policy: str = "balanced"
    budget: Budget = Budget()
    models: tuple[str, ...] | None = None


class Breaker:
    """Stops sending traffic to a model after repeated failures, then lets one request test it."""

    def __init__(self, clock: Callable[[], float], failures: int = 3, cooldown_s: float = 30):
        self.clock, self.failures, self.cooldown_s = clock, failures, cooldown_s
        self._count: dict[str, int] = {}
        self._until: dict[str, float] = {}

    def blocked(self) -> dict[str, str]:
        now = self.clock()
        return {m: "failing, on cooldown" for m, t in self._until.items() if t > now}

    def failed(self, model: str) -> None:
        self._count[model] = self._count.get(model, 0) + 1
        if self._count[model] >= self.failures:
            self._until[model] = self.clock() + self.cooldown_s

    def worked(self, model: str) -> None:
        self._count.pop(model, None)
        self._until.pop(model, None)


def tokens(text: str) -> int:
    return max(len(text) // 4, 1)


def json_problem(text: str, fmt: dict) -> str | None:
    """Why an answer does not satisfy the caller's response_format, or None if it does."""
    if fmt.get("type") not in ("json_object", "json_schema"):
        return None
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, re.S)
    try:
        value = json.loads(fenced[1] if fenced else text)
    except ValueError:
        return "not valid JSON"
    if fmt["type"] == "json_schema":
        try:
            jsonschema.validate(value, fmt["json_schema"]["schema"])
        except jsonschema.ValidationError as e:
            return f"does not match the schema: {e.message[:120]}"
    elif not isinstance(value, dict):
        return "not a JSON object"
    return None


@dataclass
class Job:
    """Everything known about a request before a model is called."""

    id: str
    team: Team
    body: dict
    question: str
    routing: Request
    policy: str
    answer_value: float
    pinned: str | None
    use_cache: bool
    scope: str
    when: datetime
    started: float
    vector: np.ndarray | None = None
    spent: float = 0.0
    attempts: int = 0
    upstream_s: float = 0.0
    errors: list[str] = field(default_factory=list)
    over_budget: BudgetExceeded | None = None
    baseline_quality: float | None = None


@dataclass
class Result:
    id: str
    model: str
    source: str  # "model", "exact" or "semantic"
    reply: Reply
    cost: float
    baseline_cost: float
    attempts: int = 1
    task: str = "general"
    policy: str = ""
    expected_quality: float | None = None
    similarity: float | None = None

    def routing(self) -> dict:
        return {
            "model": self.model,
            "source": self.source,
            "task": self.task,
            "policy": self.policy,
            "attempts": self.attempts,
            "cost_usd": round(self.cost, 8),
            "baseline_cost_usd": round(self.baseline_cost, 8),
            "saved_usd": round(self.baseline_cost - self.cost, 8),
            "expected_quality": None if self.expected_quality is None else round(self.expected_quality, 4),
            "cache_similarity": None if self.similarity is None else round(self.similarity, 4),
        }


class Gateway:
    def __init__(
        self,
        catalog: Catalog,
        router: Router,
        ledger: Ledger,
        providers: dict[str, object],
        cache: AnswerCache | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.catalog, self.router, self.ledger, self.providers = catalog, router, ledger, providers
        self.cache = cache or AnswerCache()
        self.clock = clock
        self.breaker = Breaker(clock)
        router.restore(ledger.learned())
        router.on_learn = ledger.save_learned

    # ---------------------------------------------------------------- reading the request

    def prepare(self, team: Team, body: dict, *, policy: str | None = None, no_cache: bool = False) -> Job:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise BadRequest("messages must be a non-empty list")
        if not all(isinstance(m, dict) and "role" in m for m in messages):
            raise BadRequest("every message needs a role")
        users = [flat_text(m.get("content")) for m in messages if m["role"] == "user"]
        if not users or not (last := users[-1].strip()):
            raise BadRequest("the conversation needs a user message with text")

        name = str(body.get("model") or AUTO)
        pinned, value = None, team.answer_value
        chosen = policy or (name.split(":", 1)[1] if name.startswith("auto:") else None)
        if chosen:
            if chosen not in POLICIES:
                raise BadRequest(f"unknown policy {chosen!r}; use one of {', '.join(POLICIES)}")
            value = POLICIES[chosen]
        if name != AUTO and not name.startswith("auto:"):
            if name not in self.catalog.models:
                raise BadRequest(f"unknown model {name!r}; use 'auto' or a model from /v1/models")
            pinned = name

        cap = body.get("max_completion_tokens") or body.get("max_tokens")
        if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
            raise BadRequest("max_tokens must be a positive integer")
        vision = any(
            p.get("type") == "image_url" for m in messages if isinstance(m.get("content"), list) for p in m["content"]
        )
        # Tool history needs tool support too, even if this turn sends no tool list.
        uses_tools = bool(body.get("tools")) or any(m["role"] == "tool" or m.get("tool_calls") for m in messages)
        forced = bool(body.get("tools")) and (body.get("tool_choice") or "auto") not in ("auto", "none")
        # A short follow-up ("and for Python?") means little without the question before it.
        text = f"{users[-2]}\n{last}" if len(last) < 60 and len(users) > 1 else last
        last_turn = max(i for i, m in enumerate(messages) if m["role"] == "user")
        total = sum(tokens(flat_text(m.get("content"))) for m in messages) + 4 * len(messages)
        if body.get("tools"):
            total += tokens(json.dumps(body["tools"]))
        prefix = total - tokens(flat_text(messages[last_turn].get("content"))) - 4 if len(users) > 1 else 0
        opening = json.dumps(messages[: next(i for i, m in enumerate(messages) if m["role"] == "user") + 1])
        conversation = hashlib.sha256(f"{team.name}\0{body.get('user')}\0{opening}".encode()).hexdigest()

        shared = {
            k: body.get(k)
            for k in ("response_format", "max_tokens", "max_completion_tokens", "stop", "temperature", "top_p", "seed")
        }
        context = [messages[:last_turn], messages[last_turn + 1 :], shared, pinned, chosen or team.policy]
        now = self.clock()
        # "Where is my order?" has another answer for every customer. Without `user` nobody knows whose it is.
        anyone = not personal(last) or bool(body.get("user"))
        return Job(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            team=team,
            body=body,
            question=last,
            pinned=pinned,
            answer_value=value,
            policy=chosen or team.policy,
            when=datetime.fromtimestamp(now, UTC),
            started=time.perf_counter(),
            use_cache=not (no_cache or vision or uses_tools) and cacheable(last) and anyone,
            scope=scope_key(team.name, body.get("user"), last, context),
            routing=Request(
                text=text,
                input_tokens=total,
                max_output=cap,
                tools=uses_tools,
                vision=vision,
                forced_tool=forced,
                conversation=conversation,
                prefix_tokens=prefix,
            ),
        )

    async def _embed(self, job: Job) -> None:
        if job.vector is None:
            job.vector = await asyncio.to_thread(self.router.embed, job.routing.text)

    def decide(self, job: Job, state: BudgetState | None = None) -> Decision:
        state = state or self.ledger.state(job.team.name, job.team.budget, job.when)
        value = job.answer_value
        only = set(job.team.models) if job.team.models else set(self.catalog.models)
        if state.mode == "economy" and value > POLICIES["economy"]:
            job.policy, value = f"{job.policy} (budget: economy)", POLICIES["economy"]
        if job.pinned:
            only &= {job.pinned}
        if state.mode == "local":
            only &= {m.id for m in self.catalog.models.values() if m.local}
        only &= {m.id for m in self.catalog.models.values() if m.provider in self.providers}
        blocked = {} if job.pinned else self.breaker.blocked()
        decision = self.router.decide(job.routing, job.when, value, blocked=blocked, only=only, vector=job.vector)
        job.baseline_quality = decision.baseline_quality
        return decision

    async def explain(self, team: Team, body: dict, policy: str | None = None) -> tuple[Job, Decision]:
        job = self.prepare(team, body, policy=policy)
        await self._embed(job)
        return job, self.decide(job)

    # ---------------------------------------------------------------- accounting

    def _baseline(self, usage: Usage, job: Job) -> float:
        """The same tokens on the baseline model, which would also have had a warm prompt cache."""
        prefix = job.routing.prefix_tokens
        cached = min(prefix, usage.prompt) if prefix >= MIN_CACHEABLE else 0
        same = Usage(input=usage.prompt - cached, output=usage.output, cached_input=cached)
        return self.catalog.models[self.catalog.baseline].cost(same, job.when)

    def _record(
        self,
        job: Job,
        *,
        model: str,
        source: str,
        status: str,
        usage: Usage,
        baseline: float,
        task: str,
        expected: float | None,
    ) -> None:
        total_ms = (time.perf_counter() - job.started) * 1000
        self.ledger.record(
            id=job.id,
            ts=job.when.timestamp(),
            team=job.team.name,
            task=task,
            policy=job.policy,
            model=model,
            source=source,
            status=status,
            attempts=max(job.attempts, 1),
            prompt_tokens=usage.prompt,
            output_tokens=usage.output,
            cached_tokens=usage.cached_input,
            cost=job.spent,
            baseline_cost=baseline,
            latency_ms=total_ms,
            overhead_ms=total_ms - job.upstream_s * 1000,
            expected_quality=expected,
            baseline_quality=job.baseline_quality,
        )

    def _from_cache(self, job: Job, task: str) -> Result | None:
        if not job.use_cache:
            return None
        hit = self.cache.get(job.scope, job.question, job.vector, job.when.timestamp())
        if not hit:
            return None
        stored = hit.response
        job.baseline_quality = stored["baseline_quality"]
        usage = Usage(**stored["usage"])
        baseline = self._baseline(usage, job)
        self._record(
            job,
            model=stored["model"],
            source=hit.kind,
            status="ok",
            usage=usage,
            baseline=baseline,
            task=task,
            expected=stored["expected"],
        )
        return Result(
            job.id,
            stored["model"],
            hit.kind,
            Reply(stored["message"], "stop", Usage()),
            0.0,
            baseline,
            task=task,
            policy=job.policy,
            expected_quality=stored["expected"],
            similarity=hit.similarity,
        )

    def _settle(self, job: Job, c: Candidate, reply: Reply, task: str, base_tokens: float) -> Result:
        """The call worked: charge it, learn from it, cache it."""
        now = job.when.timestamp()
        self.breaker.worked(c.model.id)
        if reply.finish == "stop":
            self.router.observe(c.model.id, base_tokens, reply.usage.output, job.routing.conversation, now)
        baseline = self._baseline(reply.usage, job)
        self._record(
            job,
            model=c.model.id,
            source="model",
            status="ok",
            usage=reply.usage,
            baseline=baseline,
            task=task,
            expected=c.quality,
        )
        if job.use_cache and reply.finish == "stop" and reply.text:
            stored = {
                "message": reply.message,
                "model": c.model.id,
                "expected": c.quality,
                "baseline_quality": job.baseline_quality,
                "usage": {"input": reply.usage.prompt, "output": reply.usage.output},
            }
            self.cache.put(job.scope, job.question, job.vector, stored, now)
        return Result(
            job.id, c.model.id, "model", reply, job.spent, baseline, max(job.attempts, 1), task, job.policy, c.quality
        )

    def _give_up(self, job: Job, task: str, last: str) -> None:
        self.ledger.release(job.id)
        self._record(
            job, model=last, source="model", status="error", usage=Usage(), baseline=0.0, task=task, expected=None
        )

    @staticmethod
    def _fail(job: Job) -> None:
        if job.attempts == 0 and job.over_budget:
            raise job.over_budget
        raise AllFailed(job.errors)

    # ---------------------------------------------------------------- calling models

    def _order(self, job: Job, decision: Decision) -> list[Candidate]:
        """Best value first. Later attempts prefer other providers, since outages hit a whole provider."""
        first, rest = decision.candidates[0], decision.candidates[1:]
        elsewhere = [c for c in rest if c.model.provider != first.model.provider]
        same = [c for c in rest if c.model.provider == first.model.provider]
        return [first, *elsewhere, *same]

    def _reserve(self, job: Job, c: Candidate) -> bool:
        # Local models cost GPU time, not budget: they may run even when the budget is gone.
        try:
            self.ledger.reserve(
                job.id, job.team.name, job.team.budget, 0.0 if c.model.local else c.cost + job.spent, job.when
            )
            return True
        except BudgetExceeded as e:
            job.over_budget = e
            return False

    def _call_body(self, job: Job, c: Candidate) -> dict:
        warm, at = self.router._warm.get(job.routing.conversation or "", (None, 0.0))
        fresh = warm == c.model.id and job.when.timestamp() - at <= 300
        cached = job.routing.prefix_tokens if fresh and job.routing.prefix_tokens >= MIN_CACHEABLE else 0
        # Underscored keys are hints for the simulated provider. Real adapters never send them.
        return job.body | {
            "_expected_output": c.output_tokens,
            "_prompt_tokens": job.routing.input_tokens,
            "_cached": cached,
        }

    async def complete(self, job: Job) -> Result:
        await self._embed(job)
        if hit := self._from_cache(job, task_type(job.routing.text)):
            return hit
        decision = self.decide(job)
        fmt, minimum, last = job.body.get("response_format") or {}, 0.0, ""
        try:
            for c in self._order(job, decision):
                if job.attempts >= MAX_ATTEMPTS:
                    break
                # After a malformed answer, only a model expected to do better is worth paying for.
                if c.quality < minimum or not self._reserve(job, c):
                    continue
                job.attempts += 1
                last, t0 = c.model.id, time.perf_counter()
                base = self.router.base_tokens(c)
                try:
                    reply = await self.providers[c.model.provider].complete(c.model, self._call_body(job, c))
                except ProviderError as e:
                    job.errors.append(f"{c.model.id}: {e}")
                    if not e.retryable:
                        raise BadRequest(f"{c.model.id} rejected the request: {e}") from e
                    self.breaker.failed(c.model.id)
                    continue
                finally:
                    job.upstream_s += time.perf_counter() - t0
                job.spent += c.model.cost(reply.usage, job.when)  # rejected answers are paid for as well
                problem = json_problem(reply.text, fmt) if reply.finish == "stop" else None
                if problem:
                    job.errors.append(f"{c.model.id}: {problem}")
                    self.router.feedback(c.model.id, decision.task, c.quality, 0.0)
                    minimum = c.quality + 1e-9
                    continue
                return self._settle(job, c, reply, decision.task, base)
        except BaseException:
            self._give_up(job, decision.task, last)
            raise
        self._give_up(job, decision.task, last)
        self._fail(job)

    async def stream(self, job: Job) -> AsyncIterator[dict | Result]:
        """Yields message deltas, then the Result. Fallback is possible until the first delta is out."""
        if (job.body.get("response_format") or {}).get("type") in ("json_object", "json_schema"):
            result = await self.complete(job)  # must be checked as a whole before anyone sees it
            calls = result.reply.message.get("tool_calls")
            yield {"tool_calls": indexed(calls)} if calls else {"content": result.reply.text}
            yield result
            return
        await self._embed(job)
        if hit := self._from_cache(job, task_type(job.routing.text)):
            yield {"content": hit.reply.text}
            yield hit
            return
        decision, last, sent, settled = self.decide(job), "", False, False
        try:
            for c in self._order(job, decision):
                if job.attempts >= MAX_ATTEMPTS:
                    break
                if not self._reserve(job, c):
                    continue
                job.attempts += 1
                last, t0, base = c.model.id, time.perf_counter(), self.router.base_tokens(c)
                chars = 0
                try:
                    async for part in self.providers[c.model.provider].stream(c.model, self._call_body(job, c)):
                        if isinstance(part, Reply):
                            job.upstream_s += time.perf_counter() - t0
                            job.spent += c.model.cost(part.usage, job.when)
                            result = self._settle(job, c, part, decision.task, base)
                            settled = True
                            yield result
                            return
                        sent = True
                        chars += len(part.get("content") or "")
                        yield part
                    raise ProviderError("the stream ended without a final message")
                except ProviderError as e:
                    job.errors.append(f"{c.model.id}: {e}")
                    if not e.retryable:
                        raise BadRequest(f"{c.model.id} rejected the request: {e}") from e
                    self.breaker.failed(c.model.id)
                    if sent:
                        raise AllFailed(job.errors) from e
                finally:
                    if chars and not settled:  # cut off or client left: the tokens so far are still billed
                        used = Usage(input=job.routing.input_tokens, output=tokens("x" * chars))
                        job.spent += c.model.cost(used, job.when)
            self._fail(job)
        finally:
            if not settled:
                self._give_up(job, decision.task, last)

    # ---------------------------------------------------------------- feedback

    def feedback(self, rid: str, score: float) -> bool:
        row = self.ledger.get(rid)
        if not row or row["status"] != "ok" or not self.ledger.set_feedback(rid, score):
            return False
        if row["source"] == "model":  # a bad cache hit says nothing about the model
            self.router.feedback(row["model"], row["task"], row["expected_quality"], score)
        return True
