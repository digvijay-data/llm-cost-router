"""HTTP API: a drop-in OpenAI chat endpoint, plus routing explanations, reports and the dashboard."""

from __future__ import annotations

import csv
import gzip
import hashlib
import hmac
import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import yaml
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi import Request as HttpRequest
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .cache import AnswerCache
from .gateway import AllFailed, BadRequest, Gateway, Result, Team
from .ledger import Budget, BudgetExceeded, Ledger
from .pricing import Catalog
from .providers import Simulated, from_env
from .router import POLICIES, NoModel, Router

ROOT = Path(__file__).resolve().parents[1]
DEMO_KEY = "demo-key"


@dataclass
class Settings:
    models: Path = ROOT / "config" / "models.yaml"
    gateway: Path = ROOT / "config" / "gateway.yaml"
    database: str = "costrouter.db"
    demo: bool = False
    admin_token: str | None = None
    providers: dict | None = None  # tests inject their own
    embed: object | None = None
    extra_teams: dict[str, Team] = field(default_factory=dict)  # key hash -> team

    @classmethod
    def from_env(cls) -> Settings:
        e = os.environ
        demo = e.get("COSTROUTER_DEMO", "").lower() in ("1", "true", "yes")
        return cls(
            models=Path(e.get("COSTROUTER_MODELS", cls.models)),
            gateway=Path(e.get("COSTROUTER_CONFIG", cls.gateway)),
            database=e.get("COSTROUTER_DB", ":memory:" if demo else cls.database),
            demo=demo,
            admin_token=e.get("COSTROUTER_ADMIN_TOKEN"),
        )


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def load_teams(path: Path) -> dict[str, Team]:
    raw = yaml.safe_load(path.read_text()) or {}
    defaults, out = raw.get("defaults") or {}, {}
    for name, t in (raw.get("teams") or {}).items():
        policy = t.get("policy", defaults.get("policy", "balanced"))
        if policy not in POLICIES:
            raise ValueError(f"team {name}: unknown policy {policy!r}")
        value = t.get("answer_value_usd")
        budget = Budget(**{**(defaults.get("budget") or {}), **(t.get("budget") or {})})
        if budget.on_limit not in ("block", "local"):
            raise ValueError(f"team {name}: on_limit must be 'block' or 'local'")
        out[t["key_sha256"]] = Team(
            name,
            float(value) if value else POLICIES[policy],
            "custom" if value else policy,
            budget,
            tuple(t["models"]) if t.get("models") else None,
        )
    return out


def load_demo(ledger: Ledger) -> None:
    path = ROOT / "data" / "demo_requests.csv.gz"
    if path.exists():
        with gzip.open(path, "rt", newline="") as f:
            for row in csv.DictReader(f):
                ledger.record(**{k: (v if v != "" else None) for k, v in row.items()})


class Feedback(BaseModel):
    id: str
    score: float = Field(ge=0, le=1, description="1 = the answer was right, 0 = it was not")


def error(status: int, message: str, kind: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": kind, "code": status}}, status)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        catalog = Catalog.load(settings.models)
        embed = settings.embed
        if embed is None:
            from .embed import get_embedder

            embedder = get_embedder()

            def embed(text: str):
                return embedder.encode([text])[0]

        if settings.demo:
            providers = {p: sim for sim in [Simulated()] for p in {m.provider for m in catalog.models.values()}}
        else:
            providers = settings.providers if settings.providers is not None else from_env()
        ledger = Ledger(settings.database)
        if settings.demo and not ledger.query("SELECT 1 FROM requests LIMIT 1"):
            load_demo(ledger)
        app.state.gateway = Gateway(catalog, Router(catalog, embed), ledger, providers, AnswerCache())
        app.state.teams = load_teams(settings.gateway) | settings.extra_teams
        if settings.demo:
            app.state.teams[hash_key(DEMO_KEY)] = Team("playground", budget=Budget(daily_usd=5.0))
        yield
        ledger.close()

    app = FastAPI(title="LLM Cost Router", version="1.0.0", lifespan=lifespan)

    def team(authorization: str = Header("")) -> Team:
        found = app.state.teams.get(hash_key(authorization.removeprefix("Bearer ").strip()))
        if not found:
            raise HTTPException(401, "missing or unknown API key")
        return found

    def admin(authorization: str = Header("")) -> None:
        if settings.demo:
            return
        if not settings.admin_token:
            raise HTTPException(403, "set COSTROUTER_ADMIN_TOKEN to use reports")
        if not hmac.compare_digest(authorization.removeprefix("Bearer ").encode(), settings.admin_token.encode()):
            raise HTTPException(401, "wrong admin token")

    @app.exception_handler(HTTPException)
    async def _http(_, e: HTTPException):
        return error(e.status_code, str(e.detail), "auth_error" if e.status_code in (401, 403) else "error")

    @app.exception_handler(BadRequest)
    async def _bad(_, e: BadRequest):
        return error(400, str(e), "invalid_request_error")

    @app.exception_handler(BudgetExceeded)
    async def _budget(_, e: BudgetExceeded):
        return error(429, str(e), "budget_exceeded")

    @app.exception_handler(NoModel)
    async def _none(_, e: NoModel):
        why = "; ".join(f"{m}: {r}" for m, r in e.excluded.items())
        return error(503, f"no available model can serve this request ({why})", "no_model")

    @app.exception_handler(AllFailed)
    async def _failed(_, e: AllFailed):
        return error(502, f"every attempt failed: {e}", "upstream_error")

    def payload(r: Result, model_name: str) -> dict:
        u = r.reply.usage
        return {
            "id": r.id,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": r.model or model_name,
            "choices": [{"index": 0, "message": r.reply.message, "finish_reason": r.reply.finish}],
            "usage": {
                "prompt_tokens": u.prompt,
                "completion_tokens": u.output,
                "total_tokens": u.prompt + u.output,
                "prompt_tokens_details": {"cached_tokens": u.cached_input},
            },
            "routing": r.routing(),
        }

    @app.post("/v1/chat/completions")
    async def chat(
        request: HttpRequest,
        who: Team = Depends(team),
        x_router_policy: str | None = Header(None),
        x_router_cache: str = Header("on"),
    ):
        try:
            body = await request.json()
        except ValueError as e:
            raise BadRequest("the body must be JSON") from e
        if not isinstance(body, dict):
            raise BadRequest("the body must be a JSON object")
        if (body.get("n") or 1) != 1:
            raise BadRequest("n > 1 is not supported")
        gateway: Gateway = app.state.gateway
        job = gateway.prepare(who, body, policy=x_router_policy, no_cache=x_router_cache.lower() == "off")
        if not body.get("stream"):
            result = await gateway.complete(job)
            headers = {
                "x-router-model": result.model,
                "x-router-source": result.source,
                "x-router-cost-usd": f"{result.cost:.8f}",
            }
            return JSONResponse(payload(result, result.model), headers=headers)

        parts = gateway.stream(job)
        first = await anext(parts)  # errors before the first token still become a normal HTTP error

        def event(delta: dict, finish: str | None = None, **more) -> str:
            chunk = {
                "id": job.id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": more.pop("model", "auto"),
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **more,
            }
            return f"data: {json.dumps(chunk)}\n\n"

        async def events():
            part = first
            yield event({"role": "assistant"})
            try:
                while True:
                    if isinstance(part, Result):
                        full = payload(part, part.model)
                        yield event(
                            {}, part.reply.finish, model=part.model, usage=full["usage"], routing=full["routing"]
                        )
                        break
                    yield event(part)
                    part = await anext(parts)
            except (AllFailed, BadRequest) as e:
                yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'upstream_error'}})}\n\n"
            finally:
                await parts.aclose()
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/v1/models")
    def models(_: Team = Depends(team)):
        names = ["auto", *(f"auto:{p}" for p in POLICIES), *app.state.gateway.catalog.models]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "llm-cost-router"} for n in names]}

    @app.post("/v1/route")
    async def route(body: dict, who: Team = Depends(team), x_router_policy: str | None = Header(None)):
        """What would happen to this request, without calling a model."""
        gateway: Gateway = app.state.gateway
        job, d = await gateway.explain(who, body, x_router_policy)
        return {
            "task": d.task,
            "policy": job.policy,
            "answer_value_usd": d.answer_value,
            "input_tokens": job.routing.input_tokens,
            "candidates": [c.as_dict() for c in d.candidates],
            "excluded": d.excluded,
        }

    @app.post("/v1/feedback")
    def feedback(f: Feedback, who: Team = Depends(team)):
        gateway: Gateway = app.state.gateway
        row = gateway.ledger.get(f.id)
        if not row or row["team"] != who.name:
            raise HTTPException(404, "unknown request id")
        if not gateway.feedback(f.id, f.score):
            raise HTTPException(409, "this request failed or already has feedback")
        return {"ok": True}

    @app.get("/api/report", dependencies=[Depends(admin)])
    def report(days: int = Query(30, ge=1, le=366), team: str | None = None):
        ledger: Ledger = app.state.gateway.ledger
        newest = ledger.query("SELECT MAX(ts) t FROM requests")[0]["t"]
        until = (newest if settings.demo and newest else time.time()) + 1
        return ledger.report(until - days * 86_400, until, team)

    @app.get("/api/requests", dependencies=[Depends(admin)])
    def recent(limit: int = Query(50, ge=1, le=500)):
        return app.state.gateway.ledger.query("SELECT * FROM requests ORDER BY ts DESC LIMIT ?", (limit,))

    @app.get("/api/catalog", dependencies=[Depends(admin)])
    def catalog():
        gateway: Gateway = app.state.gateway
        when = datetime.now(UTC)
        return {
            "baseline": gateway.catalog.baseline,
            "models": [
                {
                    "id": m.id,
                    "provider": m.provider,
                    "enabled": m.provider in gateway.providers,
                    "rates": m.rule(when).rates_at(when, 0),
                    "profile": m.profile,
                    "lift": m.lift,
                    "length_factor": round(gateway.router.length_factor(m), 3),
                }
                for m in gateway.catalog.models.values()
            ],
            "upcoming": gateway.catalog.upcoming(when),
            "cooldown": gateway.breaker.blocked(),
        }

    @app.get("/api/benchmark", dependencies=[Depends(admin)])
    def benchmark():
        return FileResponse(ROOT / "docs" / "benchmark.json", media_type="application/json")

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(admin)])
    def metrics():
        rows = app.state.gateway.ledger.query(
            "SELECT team, model, source, status, COUNT(*) n, SUM(cost) cost, SUM(baseline_cost) baseline "
            "FROM requests GROUP BY 1, 2, 3, 4"
        )
        series = [
            ("router_requests_total", "n"),
            ("router_cost_usd_total", "cost"),
            ("router_baseline_cost_usd_total", "baseline"),
        ]
        lines = []
        for name, col in series:
            lines.append(f"# TYPE {name} counter")
            for r in rows:
                labels = ",".join(f"{k}={json.dumps(r[k] or '')}" for k in ("team", "model", "source", "status"))
                lines.append(f"{name}{{{labels}}} {r[col] or 0}")
        return "\n".join(lines) + "\n"

    @app.get("/healthz")
    def health():
        return {"ok": True, "demo": settings.demo, "providers": sorted(app.state.gateway.providers)}

    app.mount("/", StaticFiles(directory=ROOT / "dashboard", html=True), name="dashboard")
    return app
