import asyncio

import pytest
from conftest import ask

from costrouter.gateway import AllFailed, BadRequest, Result, Team, json_problem
from costrouter.ledger import Budget, BudgetExceeded, Ledger
from costrouter.pricing import Usage
from costrouter.providers import ProviderError

TEAM = Team("t")
SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "x",
        "schema": {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
    },
}


def run(gateway, body, team=TEAM, **kw) -> Result:
    return asyncio.run(gateway.complete(gateway.prepare(team, body, **kw)))


def drain(gateway, body, team=TEAM):
    async def go():
        return [p async for p in gateway.stream(gateway.prepare(team, body))]

    return asyncio.run(go())


def test_costs_and_savings_are_recorded(make, catalog):
    g, p = make()
    r = run(g, ask())
    when = g.prepare(TEAM, ask()).when
    assert r.cost == pytest.approx(catalog.models[r.model].cost(p.usage, when))
    assert r.baseline_cost == pytest.approx(catalog.models["claude-opus-5-6"].cost(p.usage, when))
    row = g.ledger.get(r.id)
    assert (row["cost"], row["status"], row["model"]) == (r.cost, "ok", r.model)


def test_cache_hit_is_free_and_counts_the_avoided_cost(make):
    g, p = make()
    first, second = run(g, ask()), run(g, ask("explain how tides work?"))
    assert (second.source, second.cost, len(p.calls)) == ("exact", 0.0, 1)
    assert second.baseline_cost == pytest.approx(first.baseline_cost)
    assert run(g, ask(), no_cache=True).source == "model"
    assert run(g, ask(), team=Team("other")).source == "model"
    assert run(g, ask(), policy="quality").source == "model"  # never serve a cheaper policy's answer


def test_other_conversation_context_misses_the_cache(make):
    g, _ = make()
    run(g, ask())
    body = ask()
    body["messages"].insert(0, {"role": "system", "content": "Answer as a pirate"})
    assert run(g, body).source == "model"


def test_outage_falls_back_to_another_provider(make, catalog):
    g, p = make()
    first = run(g, ask()).model
    g, p = make({first: ProviderError("down", status=503)})
    r = run(g, ask())
    assert r.attempts == 2 and catalog.models[r.model].provider != catalog.models[first].provider


def test_breaker_opens_and_recovers(make, clock):
    g, p = make()
    first = run(g, ask()).model
    g, p = make({first: ProviderError("down")})
    for _ in range(3):
        run(g, ask(), no_cache=True)
    p.calls.clear()
    assert run(g, ask(), no_cache=True).attempts == 1 and first not in p.calls
    p.script.clear()
    clock.t += 31
    assert run(g, ask(), no_cache=True).model == first


def test_a_bad_request_is_not_retried(make):
    g, p = make()
    first = run(g, ask()).model
    g, p = make({first: ProviderError("bad", retryable=False, status=400)})
    with pytest.raises(BadRequest):
        run(g, ask())
    assert p.calls == [first]
    assert g.ledger.query("SELECT status FROM requests") == [{"status": "error"}]


def test_everything_down(make, catalog):
    g, p = make({m: ProviderError("down") for m in catalog.models})
    with pytest.raises(AllFailed):
        run(g, ask())
    assert len(p.calls) == 3 and not g.ledger._held


def test_malformed_json_escalates_to_a_better_model_and_is_paid_for(make, catalog):
    g, p = make()
    first = run(g, ask()).model
    g, p = make({m: '{"n": 1}' for m in catalog.models} | {first: "sorry, no"})
    r = run(g, ask(response_format=SCHEMA))
    assert r.reply.text == '{"n": 1}' and r.attempts == 2
    when = g.prepare(TEAM, ask()).when
    assert r.cost == pytest.approx(sum(catalog.models[m].cost(p.usage, when) for m in p.calls))
    assert g.router.correction(first, r.task) < 0  # the router learns from the failure


@pytest.mark.parametrize(
    "text,ok",
    [('{"n": 1}', True), ('```json\n{"n": 1}\n```', True), ('{"n": "1"}', False), ("{}", False), ("n is 1", False)],
)
def test_json_check(text, ok):
    assert (json_problem(text, SCHEMA) is None) == ok


def test_budget_soft_limit_then_block(make):
    g, p = make(usage=Usage(input=1000, output=2000))
    team = Team("t", 1.0, "quality", Budget(daily_usd=0.10, soft=0.5))
    policies = []
    with pytest.raises(BudgetExceeded):
        for i in range(500):
            policies.append(run(g, ask(f"Question about topic{i} please"), team).policy)
    assert policies[0] == "quality" and policies[-1] == "quality (budget: economy)"
    # Actual usage can exceed the estimate held in advance, but only by the last call.
    assert g.ledger.spent("t", g.prepare(team, ask()).when)[0] < 0.13


def test_budget_limit_can_keep_local_models_running(make, clock):
    g, p = make(usage=Usage(input=1000, output=2000))
    team = Team("t", 1.0, "quality", Budget(daily_usd=0.03, on_limit="local"))
    models = [run(g, ask(f"Question about topic{i} please"), team).model for i in range(12)]
    assert models[0] != "granite-4.0-micro" and models[-1] == "granite-4.0-micro"
    clock.t += 86_400
    assert run(g, ask("A new day begins"), team).model != "granite-4.0-micro"


def test_parallel_requests_cannot_overspend_together(make):
    g, p = make()
    job = g.prepare(TEAM, ask())
    budget = Budget(daily_usd=1.0)
    g.ledger.reserve("a", "t", budget, 0.6, job.when)
    with pytest.raises(BudgetExceeded):
        g.ledger.reserve("b", "t", budget, 0.6, job.when)
    g.ledger.release("a")
    g.ledger.reserve("b", "t", budget, 0.6, job.when)


def test_pinned_model_and_team_allow_list(make):
    from costrouter.router import NoModel

    g, _ = make()
    assert run(g, ask(model="claude-opus-5-6")).model == "claude-opus-5-6"
    team = Team("t", models=("gpt-6-luna",))
    assert run(g, ask(), team).model == "gpt-6-luna"
    with pytest.raises(NoModel):
        run(g, ask("Something new", model="claude-opus-5-6"), team)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"messages": []},
        {"messages": [{"role": "system", "content": "x"}]},
        ask(model="nope"),
        ask(max_tokens=0),
        ask(model="auto:luxury"),
        {"messages": ["hi"]},
    ],
)
def test_bad_requests(make, body):
    with pytest.raises(BadRequest):
        make()[0].prepare(TEAM, body)


def test_stream_success_and_fallback_before_first_token(make):
    g, p = make()
    parts = drain(g, ask())
    first = parts[-1].model
    assert "".join(x["content"] for x in parts[:-1]) == "ok"
    g, p = make({first: ProviderError("down")})
    parts = drain(g, ask())
    assert parts[-1].attempts == 2 and len(g.ledger.query("SELECT * FROM requests")) == 1


def test_stream_cut_in_the_middle_is_billed_and_not_replayed(make):
    g, p = make()
    first = run(g, ask()).model
    g, p = make({first: "one two <cut> three"})
    with pytest.raises(AllFailed):
        drain(g, ask())
    (row,) = g.ledger.query("SELECT * FROM requests")
    assert row["status"] == "error" and row["cost"] > 0 and p.calls == [first] and not g.ledger._held


def test_client_leaving_mid_stream_is_still_accounted_for(make):
    g, p = make({m: "one two three" for m in make()[0].catalog.models})

    async def go():
        s = g.stream(g.prepare(TEAM, ask()))
        await anext(s)
        await s.aclose()

    asyncio.run(go())
    (row,) = g.ledger.query("SELECT * FROM requests")
    assert row["cost"] > 0 and not g.ledger._held


def test_feedback_counts_once(make):
    g, _ = make()
    r = run(g, ask())
    assert g.feedback(r.id, 0.0) and not g.feedback(r.id, 0.0) and not g.feedback("missing", 1.0)
    assert g.router.correction(r.model, r.task) < 0


def test_personal_answers_need_a_user_to_be_shared(make):
    """Without `user`, one customer's order status must never be served to the next customer."""
    gateway, provider = make()
    for _ in range(2):
        assert run(gateway, ask("Where is my order?")).source == "model"
    first = run(gateway, ask("Where is my order?", user="u1"))
    again = run(gateway, ask("Where is my order?", user="u1"))
    other = run(gateway, ask("Where is my order?", user="u2"))
    assert (first.source, again.source, other.source) == ("model", "exact", "model")


def test_learning_survives_a_restart(make, tmp_path):
    path = str(tmp_path / "ledger.db")
    gateway, _ = make(usage=Usage(input=100, output=900), ledger=Ledger(path))
    result = run(gateway, ask())
    assert gateway.feedback(result.id, 0.0)
    model = gateway.catalog.models[result.model]
    learned = gateway.router.correction(result.model, result.task), gateway.router.length_factor(model)
    gateway.ledger.close()
    fresh, _ = make(ledger=Ledger(path))
    assert (fresh.router.correction(result.model, result.task), fresh.router.length_factor(model)) == learned
    assert learned[0] < 0


def test_a_forced_tool_call_goes_to_a_model_that_accepts_it(make):
    gateway, _ = make()
    tool = {"type": "function", "function": {"name": "f"}}
    job = gateway.prepare(TEAM, ask(tools=[tool], tool_choice="required"))
    job.vector = gateway.router.embed("x")
    excluded = gateway.decide(job).excluded
    assert "claude-opus-5-6" in excluded and "claude-haiku-5-5" not in excluded
    job = gateway.prepare(TEAM, ask(tools=[tool]))
    job.vector = gateway.router.embed("x")
    assert "claude-opus-5-6" not in gateway.decide(job).excluded
