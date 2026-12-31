import numpy as np
import pytest
from conftest import fake_embed

from costrouter.cache import AnswerCache, cacheable, differs, personal, scope_key


@pytest.mark.parametrize(
    "a,b,why",
    [
        ("Where is order 4411?", "Where is order 4417?", "numbers"),
        ("Give me two ideas", "Give me three ideas", "numbers"),
        ("Foods with gluten", "Foods without gluten", "negation"),
        ("How do I enable alerts?", "How do I disable alerts?", "opposites"),
        ("Do you deliver to Pune?", "Do you deliver to Jaipur?", "names"),
        ("Convert usd to inr", "Convert inr to usd", "word order"),
        ("Is the mango pickle hot?", "Is the lemon pickle hot?", "one word changed"),
    ],
)
def test_look_alikes_are_told_apart(a, b, why):
    assert differs(a, b) == why
    assert differs(b, a) is not None


@pytest.mark.parametrize(
    "a,b",
    [
        ("What are your delivery hours?", "When do you deliver?"),
        ("How do I install Docker on Ubuntu?", "install docker on ubuntu"),
        ("Give me 2 ideas", "Give me two ideas"),
        ("Do you deliver to Pune?", "is delivery to pune available?"),
    ],
)
def test_paraphrases_pass(a, b):
    assert differs(a, b) is None


def test_fresh_questions_are_not_cached():
    assert not cacheable("What is the latest price of gold?")
    assert not cacheable("Who won today?")
    assert cacheable("What is GST?")


def test_scopes_keep_teams_and_people_apart():
    q = "Where is my parcel?"
    assert scope_key("a", "u1", q, []) != scope_key("a", "u2", q, [])
    assert scope_key("a", "u1", "What is GST?", []) == scope_key("a", "u2", "What is GST?", [])
    assert scope_key("a", None, "What is GST?", []) != scope_key("b", None, "What is GST?", [])
    assert scope_key("a", None, "x", ["system A"]) != scope_key("a", None, "x", ["system B"])


def test_exact_expiry_and_size_limit():
    c = AnswerCache(ttl_s=10, max_per_scope=2)
    for i, q in enumerate(["alpha one", "beta two", "gamma three"]):
        c.put("s", q, fake_embed(q), {"n": i}, now=i)
    assert len(c) == 2 and c.get("s", "alpha one", fake_embed("alpha one"), 3) is None
    assert c.get("s", " GAMMA  three? ", np.zeros(384, np.float32), 3).kind == "exact"
    assert c.get("other", "gamma three", fake_embed("gamma three"), 3) is None
    assert c.get("s", "gamma three", fake_embed("gamma three"), 13) is None and len(c) == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Where is my order?", True),
        ("When will I get paid?", True),
        ("mera order kahan hai", True),
        ("मेरा ऑर्डर कहाँ है", True),
        ("How do I return a damaged item?", False),
        ("Can I pay by UPI?", False),
        ("What is GST?", False),
    ],
)
def test_personal_questions(text, expected):
    assert personal(text) == expected


def test_total_size_is_bounded_and_drops_the_least_used_scope():
    c = AnswerCache(max_total=3)
    v = fake_embed("alpha")
    for i, scope in enumerate("abc"):
        c.put(scope, "alpha", v, {"n": i}, now=i)
    assert c.get("a", "alpha", v, 3)  # used again, so "b" is now the oldest
    c.put("d", "alpha", v, {"n": 3}, now=4)
    assert len(c) == 3 and c.get("b", "alpha", v, 4) is None and c.get("a", "alpha", v, 4)
