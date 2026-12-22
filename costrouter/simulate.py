"""Replay a month of SIMULATED traffic through the real gateway, on a virtual clock.

Real: routing, prices, cache, budgets, fallback, accounting. Simulated: the requests and the
providers' answers. Company, teams and questions are fictional.

    python -m costrouter.simulate      # writes data/demo_requests.csv.gz and dashboard/demo.json
"""

from __future__ import annotations

import asyncio
import csv
import gzip
import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .cache import AnswerCache
from .embed import get_embedder
from .gateway import AllFailed, Gateway, Team
from .ledger import COLUMNS, Budget, BudgetExceeded, Ledger
from .pricing import Catalog
from .providers import Simulated
from .router import POLICIES, Router

ROOT = Path(__file__).resolve().parents[1]
START, DAYS = datetime(2026, 11, 22, tzinfo=UTC), 30
OUTAGE = (datetime(2026, 12, 9, 9, tzinfo=UTC), datetime(2026, 12, 9, 15, tzinfo=UTC), "anthropic")

CITIES = ["Pune", "Jaipur", "Lucknow", "Indore", "Kochi", "Surat", "Nagpur", "Bhopal", "Mysuru", "Patna"]
ITEMS = ["basmati rice", "cold-pressed mustard oil", "paneer", "almonds", "filter coffee", "ghee", "poha", "atta"]
SUPPORT = [
    ["What are your delivery hours?", "When do you deliver?", "delivery hours?", "What time do deliveries run?"],
    ["How do I return a damaged item?", "What is the process to return a damaged product?", "return damaged item"],
    ["Do you deliver to {city}?", "Is delivery available in {city}?", "Can I get delivery in {city}?"],
    ["Which payment methods do you accept?", "What payment options are there?", "Can customers pay by UPI?"],
    ["How long does a refund take?", "When will a refund arrive in the bank?", "refund time?"],
    ["Is there a minimum order value?", "What is the minimum order amount?"],
    ["How do I change the delivery address on an order?", "Can the delivery address be changed after ordering?"],
    ["Is the {item} vegan?", "Is your {item} suitable for vegans?"],
    ["Where is order {n}?", "Track order {n}", "Order {n} has not arrived, where is it?"],
    ["What is the shelf life of {item}?", "How long does {item} stay fresh?"],
    ["How do I cancel order {n}?", "Cancel order {n} please"],
]
OPS = [
    "Extract brand, weight and price as JSON: Farmhouse {item} {n} g pack, MRP Rs {m}",
    "Classify this review as quality, delivery, price or other: 'The {item} was stale and arrived {m} hours late.'",
    "Extract the invoice number, date and total from: INV-{n}, 12 Nov 2026, {item}, total Rs {m}",
    "Tag this product listing with category and allergens: {item}, {m} g, packed in {city}",
]
DEV = [
    "Write a Python function that retries a failed HTTP call up to {m} times with backoff, and add unit tests",
    "This SQL query scans {n} rows. Refactor it to use an index and explain why it is faster",
    "Debug this stack trace: KeyError 'sku_{n}' in the inventory sync job, and propose a fix",
    "Design an idempotent API endpoint for order {n} payments and compare two approaches to locking",
    "Write a regex that matches Indian PIN codes and invoice codes such as INV-{n}",
]
ANALYTICS = [
    "Compute the break-even order volume if fixed cost is Rs {n} and the margin per order is Rs {m}. Show the steps",
    "Compare a dark-store strategy with a marketplace strategy for {city} and recommend one, with trade-offs",
    "Orders in {city} fell {m} percent week over week. Analyze the likely root causes and plan how to test each",
    "What is the probability of at least {m} stockouts in 90 days if each day has a 2 percent chance?",
]
MARKETING = [
    "Write a short WhatsApp message announcing {m} percent off on {item} in {city}",
    "Translate to Hindi: Your {item} is packed and leaves our {city} store in {m} minutes",
    "Draft an Instagram caption for {item} with a festive tone, under {m} words",
    "Write a 600 word blog post on how {item} is sourced near {city}",
]
# team: (requests per weekday, system and context tokens, question lists, max output tokens)
TRAFFIC = {
    "support-bot": (190, 1500, SUPPORT, 300),
    "catalog-ops": (90, 350, OPS, 200),
    "dev-copilot": (45, 2600, DEV, None),
    "analytics": (22, 1200, ANALYTICS, None),
    "marketing": (28, 250, MARKETING, None),
}
TEAMS = {
    "support-bot": Team("support-bot", 0.02, "custom", Budget(daily_usd=3)),
    "catalog-ops": Team("catalog-ops", POLICIES["economy"], "economy", Budget(daily_usd=1)),
    "dev-copilot": Team("dev-copilot", 0.30, "custom", Budget(daily_usd=2.0, on_limit="local")),
    "analytics": Team("analytics", POLICIES["quality"], "quality", Budget(monthly_usd=40)),
    "marketing": Team("marketing", POLICIES["balanced"], "balanced", Budget(daily_usd=1)),
}


def workload(rng: random.Random) -> list[tuple[datetime, str, str]]:
    out = []
    for day in range(DAYS):
        date = START + timedelta(days=day)
        for team, (volume, _, questions, _) in TRAFFIC.items():
            weekend = 1.15 if team == "support-bot" else 0.25
            n = round(volume * (weekend if date.weekday() >= 5 else 1) * rng.uniform(0.85, 1.15) * (1 + day * 0.006))
            for _ in range(n):
                hour = min(max(rng.gauss(9.5, 3.2), 0), 23.99)  # UTC; mid-afternoon in India
                q = rng.choice(questions)
                q = rng.choice(q) if isinstance(q, list) else q
                text = q.format(
                    city=rng.choice(CITIES), item=rng.choice(ITEMS), n=rng.randint(1000, 9999), m=rng.randint(3, 45)
                )
                out.append((date + timedelta(hours=hour), team, text))
    return sorted(out)


async def replay(seed: int = 11) -> tuple[Ledger, Gateway]:
    rng = random.Random(seed)
    calls = workload(rng)
    texts = sorted({t for _, _, t in calls})
    vectors = dict(zip(texts, get_embedder().encode(texts, batch_size=64), strict=True))
    clock = [START.timestamp()]
    catalog, provider, ledger = Catalog.load(ROOT / "config" / "models.yaml"), Simulated(seed), Ledger()
    gateway = Gateway(
        catalog,
        Router(catalog, vectors.__getitem__),
        ledger,
        {m.provider: provider for m in catalog.models.values()},
        AnswerCache(),
        clock=lambda: clock[0],
    )
    lost = {"budget": 0, "failed": 0}
    for when, team, text in calls:
        clock[0] = when.timestamp()
        provider.down = {OUTAGE[2]} if OUTAGE[0] <= when < OUTAGE[1] else set()
        _, context, _, cap = TRAFFIC[team]
        messages = [{"role": "system", "content": "x" * context * 4}, {"role": "user", "content": text}]
        try:
            job = gateway.prepare(TEAMS[team], {"messages": messages, "max_tokens": cap})
            await gateway.complete(job)
        except BudgetExceeded:
            lost["budget"] += 1
        except AllFailed:
            lost["failed"] += 1
    print(f"{len(calls)} requests, stopped by budget: {lost['budget']}, failed: {lost['failed']}")
    return ledger, gateway


EXAMPLES = [
    "What are your delivery hours?",
    "Classify this ticket as billing, delivery or other: my order never arrived",
    "Write a Python function that merges overlapping intervals, with unit tests",
    "Design a multi-region Postgres failover strategy and compare logical with physical replication",
    "Find the sum of all integers n such that n^2 + 7n + 89 is a perfect square.",
    "Draft a polite email that says a refund is on its way",
]


def examples(gateway: Gateway) -> list[dict]:
    """Routing decisions for the static dashboard, which has no server to ask."""
    embedder, out = get_embedder(), []
    gateway.router.embed = lambda t: embedder.encode([t])[0]
    for text in EXAMPLES:
        policies = {}
        for name in POLICIES:
            job, d = asyncio.run(
                gateway.explain(Team("playground"), {"messages": [{"role": "user", "content": text}]}, name)
            )
            policies[name] = {
                "task": d.task,
                "policy": name,
                "answer_value_usd": d.answer_value,
                "input_tokens": job.routing.input_tokens,
                "candidates": [c.as_dict() for c in d.candidates],
                "excluded": d.excluded,
            }
        out.append({"text": text, "policies": policies})
    return out


def main() -> None:
    ledger, gateway = asyncio.run(replay())
    rows = ledger.query("SELECT * FROM requests ORDER BY ts")
    for i, r in enumerate(rows):
        # Timings of a simulated call mean nothing, so they are left out.
        r.update(id=f"sim-{i:06d}", ts=round(r["ts"], 1), latency_ms=None, overhead_ms=None)
        for k in ("cost", "baseline_cost"):
            r[k] = round(r[k], 8)
        for k in ("expected_quality", "baseline_quality"):
            r[k] = None if r[k] is None else round(r[k], 4)
    with gzip.open(ROOT / "data" / "demo_requests.csv.gz", "wt", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    report = ledger.report(0, 4e9)
    report["latency_ms"] = {"p50": None, "p95": None}
    now = datetime.now(UTC)
    catalog = gateway.catalog
    demo = {
        "report": report,
        "teams": {t: ledger.report(0, 4e9, t) | {"latency_ms": {}} for t in TEAMS},
        "examples": examples(gateway),
        "catalog": {
            "baseline": catalog.baseline,
            "upcoming": catalog.upcoming(now),
            "models": [
                {
                    "id": m.id,
                    "provider": m.provider,
                    "enabled": True,
                    "rates": m.rule(now).rates_at(now, 0),
                    "profile": m.profile,
                    "lift": m.lift,
                }
                for m in catalog.models.values()
            ],
        },
        "benchmark": json.loads((ROOT / "docs" / "benchmark.json").read_text()),
    }
    (ROOT / "dashboard" / "demo.json").write_text(json.dumps(demo, separators=(",", ":")))
    t = report["totals"]
    print(
        f"cost ${t['cost']:.2f}, baseline ${t['baseline']:.2f}, saved {1 - t['cost'] / t['baseline']:.1%}, "
        f"cache {t['cache_hits'] / t['requests']:.1%}, rescued {t['rescued']}, quality {t['quality']:.3f} "
        f"vs {t['baseline_quality']:.3f}"
    )
    for r in report["by_team"] + report["by_model"]:
        print(f"  {r['key']:24} {r['requests']:6} ${r['cost']:8.3f} of ${r['baseline']:8.2f}  cache {r['cache_hits']}")


if __name__ == "__main__":
    main()
