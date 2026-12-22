import json

import pytest
from conftest import ROOT, FakeProvider, ask, fake_embed
from fastapi.testclient import TestClient

from costrouter.api import Settings, create_app, hash_key, load_teams
from costrouter.gateway import Team
from costrouter.providers import ProviderError

AUTH = {"Authorization": "Bearer k1"}
ADMIN = {"Authorization": "Bearer root"}


@pytest.fixture
def client():
    provider = FakeProvider()
    settings = Settings(
        database=":memory:",
        admin_token="root",
        embed=fake_embed,
        providers=dict.fromkeys(("local", "openai", "anthropic", "google", "deepseek"), provider),
        extra_teams={hash_key("k1"): Team("one"), hash_key("k2"): Team("two")},
    )
    with TestClient(create_app(settings)) as c:
        c.provider = provider
        yield c


def test_keys_are_required(client):
    assert client.post("/v1/chat/completions", json=ask()).status_code == 401
    assert client.get("/api/report").status_code == 401
    assert client.get("/api/report", headers=AUTH).status_code == 401
    assert client.get("/metrics", headers=ADMIN).status_code == 200


def test_chat_completion_shape(client):
    r = client.post("/v1/chat/completions", json=ask(), headers=AUTH)
    d = r.json()
    assert d["object"] == "chat.completion" and d["choices"][0]["message"]["content"] == "ok"
    assert d["usage"]["total_tokens"] == 150 and r.headers["x-router-model"] == d["model"]
    assert d["routing"]["saved_usd"] > 0


def test_streaming_shape(client):
    r = client.post("/v1/chat/completions", json=ask(stream=True), headers=AUTH)
    events = [x[6:] for x in r.text.strip().split("\n\n")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "ok"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and chunks[-1]["usage"]["completion_tokens"] == 50


def test_error_statuses(client):
    post = lambda **kw: client.post("/v1/chat/completions", headers=AUTH, **kw)  # noqa: E731
    assert post(content="{").status_code == 400
    assert post(json=ask(model="nope")).json()["error"]["type"] == "invalid_request_error"
    models = client.app.state.gateway.catalog.models
    client.provider.script = {m: ProviderError("down") for m in models}
    assert post(json=ask()).status_code == 502
    assert post(json=ask(stream=True)).status_code == 502


def test_route_explains_without_calling(client):
    d = client.post("/v1/route", json=ask(), headers=AUTH).json()
    assert len(d["candidates"]) == 10 and client.provider.calls == []


def test_feedback_belongs_to_the_team(client):
    rid = client.post("/v1/chat/completions", json=ask(), headers=AUTH).json()["id"]
    f = {"id": rid, "score": 1}
    assert client.post("/v1/feedback", json=f, headers={"Authorization": "Bearer k2"}).status_code == 404
    assert client.post("/v1/feedback", json=f, headers=AUTH).status_code == 200
    assert client.post("/v1/feedback", json=f, headers=AUTH).status_code == 409


def test_report_adds_up(client):
    for q in ("Explain tides", "Explain tides", "Explain rainbows"):
        client.post("/v1/chat/completions", json=ask(q), headers=AUTH)
    d = client.get("/api/report", headers=ADMIN).json()
    assert (d["totals"]["requests"], d["totals"]["cache_hits"]) == (3, 1)
    assert sum(m["cost"] for m in d["by_model"]) == pytest.approx(d["totals"]["cost"])


def test_team_config(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text(
        "defaults: {budget: {daily_usd: 5}}\nteams:\n"
        "  a: {key_sha256: abc, policy: economy, budget: {on_limit: local}}\n"
    )
    team = load_teams(f)["abc"]
    assert (team.policy, team.budget.daily_usd, team.budget.on_limit) == ("economy", 5, "local")
    f.write_text("teams:\n  a: {key_sha256: abc, policy: luxury}\n")
    with pytest.raises(ValueError):
        load_teams(f)
    assert load_teams(ROOT / "config" / "gateway.yaml") == {}
