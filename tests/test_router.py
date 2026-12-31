from datetime import UTC, datetime

import pytest
from conftest import fake_embed

from costrouter.router import PRIOR_WEIGHT, NoModel, Request, Router, task_type

NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)


@pytest.fixture
def router(catalog):
    return Router(catalog, fake_embed)


def test_worth_more_buys_better_models(router):
    r = Request("Design a payment ledger and compare the trade-offs", 300)
    picks = [router.decide(r, NOW, v).best for v in (0.0, 0.002, 0.1, 100.0)]
    assert picks[0].model.id == "granite-4.0-micro"  # an answer worth nothing: the cheapest model
    assert [p.quality for p in picks] == sorted(p.quality for p in picks)
    assert [p.cost for p in picks] == sorted(p.cost for p in picks)


def test_capability_filters(router):
    d = router.decide(Request("hi there", 10, tools=True), NOW, 0.1)
    assert all(c.model.tools for c in d.candidates) and d.excluded["granite-4.0-micro"] == "no tool support"
    d = router.decide(Request("hi there", 200_000), NOW, 0.1)
    assert d.excluded == {"granite-4.0-micro": "context too small"}
    with pytest.raises(NoModel) as e:
        router.decide(Request("hi there", 10), NOW, 0.1, only=[])
    assert len(e.value.excluded) == 10


def test_feedback_moves_estimates_slowly_then_surely(router):
    r = Request("Explain how tides work", 50)
    before = {c.model.id: c.quality for c in router.decide(r, NOW, 0.1).candidates}
    for _ in range(PRIOR_WEIGHT):
        router.feedback("gpt-6-luna", task_type(r.text), 0.8, 0.0)
    after = {c.model.id: c.quality for c in router.decide(r, NOW, 0.1).candidates}
    assert after["gpt-6-luna"] == pytest.approx(before["gpt-6-luna"] - 0.4, abs=1e-6)
    assert after["claude-haiku-5-5"] == before["claude-haiku-5-5"]


def test_answer_length_is_learned(router, catalog):
    m = catalog.models["gpt-6-luna"]
    assert router.length_factor(m) == 1.5
    for _ in range(200):
        router.observe(m.id, 100, 300, None)
    assert router.length_factor(m) == pytest.approx(3.0, abs=0.3)


def test_warm_prompt_cache_keeps_a_conversation_on_its_model(router):
    now = NOW.timestamp()
    r = Request("and what about refunds?", 60_000, max_output=100, conversation="c1", prefix_tokens=59_000)
    cold = {c.model.id: c.cost for c in router.decide(r, NOW, 0.1).candidates}
    router.observe("claude-sonnet-5-6", 100, 100, "c1", now - 60)
    warm = {c.model.id: c.cost for c in router.decide(r, NOW, 0.1).candidates}
    assert warm["claude-sonnet-5-6"] < cold["claude-sonnet-5-6"] * 0.15
    assert warm["claude-opus-5-6"] == cold["claude-opus-5-6"]
    router.observe("claude-sonnet-5-6", 100, 100, "c1", now - 600)  # cache has gone cold
    assert {c.model.id: c.cost for c in router.decide(r, NOW, 0.1).candidates}["claude-sonnet-5-6"] == pytest.approx(
        cold["claude-sonnet-5-6"], rel=0.01
    )


@pytest.mark.parametrize(
    "text,task",
    [
        ("Refactor this SQL query", "code"),
        ("Classify the review", "extraction"),
        ("What is the probability of rain given clouds", "math"),
        ("Summarize this call", "summary"),
        ("Draft an email", "writing"),
        ("Compare both vendors", "analysis"),
        ("Hello there", "general"),
    ],
)
def test_task_labels(text, task):
    assert task_type(text) == task
