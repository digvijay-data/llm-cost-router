from datetime import UTC, datetime

import pytest

from costrouter.pricing import Usage

NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)


def test_plain_cost(catalog):
    cost = catalog.models["claude-opus-5-6"].cost(Usage(input=1000, output=500), NOW)
    assert cost == pytest.approx(0.004 + 0.010)


def test_cached_and_written_tokens_have_their_own_rate(catalog):
    u = Usage(input=0, output=0, cached_input=1_000_000, cache_write=1_000_000)
    assert catalog.models["claude-sonnet-5-6"].cost(u, NOW) == pytest.approx(0.10 + 2.50)


def test_price_changes_on_its_date(catalog):
    m, u = catalog.models["gemini-3.8-flash"], Usage(input=1_000_000)
    assert m.cost(u, datetime(2026, 12, 31, 23, 59, tzinfo=UTC)) == pytest.approx(0.75)
    assert m.cost(u, datetime(2027, 1, 1, tzinfo=UTC)) == pytest.approx(1.50)
    assert [c["model"] for c in catalog.upcoming(NOW)] == ["gemini-3.8-flash"]
    assert catalog.upcoming(datetime(2027, 1, 1, tzinfo=UTC)) == []


@pytest.mark.parametrize(
    "day,hour,rate",
    [
        (22, 0, 0.15),
        (22, 1, 0.30),
        (22, 3, 0.30),
        (22, 4, 0.15),
        (22, 9, 0.30),
        (22, 10, 0.15),
        (26, 2, 0.15),  # Saturday
    ],
)
def test_peak_hours(catalog, day, hour, rate):
    when = datetime(2026, 12, day, hour, 30, tzinfo=UTC)
    assert catalog.models["deepseek-flash"].cost(Usage(input=1_000_000), when) == pytest.approx(rate)


def test_long_prompts_switch_every_rate(catalog):
    m = catalog.models["claude-haiku-5-5"]
    assert m.cost(Usage(input=100_000, output=1000), NOW) == pytest.approx(0.0105)
    assert m.cost(Usage(input=100_001, output=1000), NOW) == pytest.approx(0.0525, rel=1e-4)
    # The whole prompt counts, cached part included.
    assert m.cost(Usage(input=1, cached_input=100_000), NOW) == pytest.approx(0.005, rel=1e-3)
