"""SQLite ledger: every request, what it cost, what the baseline would have cost, and team budgets."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime

COLUMNS = {
    "id": "TEXT PRIMARY KEY",
    "ts": "REAL",
    "team": "TEXT",
    "task": "TEXT",
    "policy": "TEXT",
    "model": "TEXT",
    "source": "TEXT",
    "status": "TEXT",
    "attempts": "INTEGER",
    "prompt_tokens": "INTEGER",
    "output_tokens": "INTEGER",
    "cached_tokens": "INTEGER",
    "cost": "REAL",
    "baseline_cost": "REAL",
    "latency_ms": "REAL",
    "overhead_ms": "REAL",
    "expected_quality": "REAL",
    "baseline_quality": "REAL",
    "feedback": "REAL",
}


class BudgetExceeded(Exception):
    def __init__(self, team: str, period: str, limit: float, spent: float):
        super().__init__(f"{team} has used its {period} budget (${spent:.4f} of ${limit:.2f})")
        self.team, self.period, self.limit, self.spent = team, period, limit, spent


@dataclass(frozen=True)
class Budget:
    daily_usd: float | None = None
    monthly_usd: float | None = None
    soft: float = 0.8  # from this share of the budget on, route on the economy policy
    on_limit: str = "block"  # "block" or "local": keep answering, but only with self-hosted models


@dataclass(frozen=True)
class BudgetState:
    used: float  # largest share used of the daily and monthly budget
    mode: str  # "normal", "economy", "local"


def period_starts(when: datetime) -> tuple[float, float]:
    day = when.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return day.timestamp(), day.replace(day=1).timestamp()


class Ledger:
    def __init__(self, path: str = ":memory:"):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        cols = ", ".join(f"{k} {v}" for k, v in COLUMNS.items())
        self._db.execute(f"CREATE TABLE IF NOT EXISTS requests ({cols})")
        self._db.execute("CREATE INDEX IF NOT EXISTS by_team ON requests (team, ts)")
        self._db.execute("CREATE INDEX IF NOT EXISTS by_ts ON requests (ts)")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS learned "
            "(kind TEXT, model TEXT, task TEXT, a REAL, b REAL, PRIMARY KEY (kind, model, task))"
        )
        self._held: dict[str, tuple[str, float]] = {}

    def close(self) -> None:
        self._db.close()

    # ---------------------------------------------------------------- budgets

    def spent(self, team: str, when: datetime) -> tuple[float, float]:
        """Settled spend today and this month, plus money reserved by calls still running."""
        day, month = period_starts(when)
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(SUM(CASE WHEN ts >= ? THEN cost END), 0) d, COALESCE(SUM(cost), 0) m "
                "FROM requests WHERE team = ? AND ts >= ?",
                (day, team, month),
            ).fetchone()
            held = sum(c for t, c in self._held.values() if t == team)
        return row["d"] + held, row["m"] + held

    def state(self, team: str, budget: Budget, when: datetime, extra: float = 0.0) -> BudgetState:
        """Raises BudgetExceeded when the next call must not go out."""
        used = 0.0
        spent = self.spent(team, when)
        for period, limit, amount in zip(
            ("daily", "monthly"), (budget.daily_usd, budget.monthly_usd), spent, strict=True
        ):
            if limit is None:
                continue
            share = (amount + extra) / limit if limit > 0 else float("inf")
            if share >= 1 and budget.on_limit == "block":
                raise BudgetExceeded(team, period, limit, amount)
            used = max(used, share)
        return BudgetState(used, "local" if used >= 1 else "economy" if used >= budget.soft else "normal")

    def reserve(self, rid: str, team: str, budget: Budget, amount: float, when: datetime) -> None:
        """Hold the expected cost before calling, so parallel requests cannot overspend together."""
        with self._lock:
            self._held.pop(rid, None)
            if amount > 0:
                state = self.state(team, budget, when, extra=amount)
                if state.mode == "local":
                    raise BudgetExceeded(team, "remaining", budget.daily_usd or budget.monthly_usd or 0, amount)
            self._held[rid] = (team, amount)

    def release(self, rid: str) -> None:
        with self._lock:
            self._held.pop(rid, None)

    # ---------------------------------------------------------------- requests

    def record(self, **row) -> None:
        keys = ", ".join(row)
        with self._lock:
            self._held.pop(row["id"], None)
            self._db.execute(f"INSERT INTO requests ({keys}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))

    def get(self, rid: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM requests WHERE id = ?", (rid,)).fetchone()
        return dict(row) if row else None

    def set_feedback(self, rid: str, score: float) -> bool:
        """True only for the first vote on a request, so one answer cannot be voted on repeatedly."""
        with self._lock:
            cur = self._db.execute("UPDATE requests SET feedback = ? WHERE id = ? AND feedback IS NULL", (score, rid))
        return cur.rowcount == 1

    def learned(self) -> list[tuple[str, str, str, float, float]]:
        with self._lock:
            return [tuple(r) for r in self._db.execute("SELECT kind, model, task, a, b FROM learned")]

    def save_learned(self, kind: str, model: str, task: str, a: float, b: float) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO learned VALUES (?, ?, ?, ?, ?)", (kind, model, task, a, b))

    def query(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args)]

    def report(self, since: float, until: float, team: str | None = None) -> dict:
        where, args = "ts >= ? AND ts < ?", [since, until]
        if team:
            where, args = where + " AND team = ?", [*args, team]
        args = tuple(args)
        agg = (
            "COUNT(*) requests, COALESCE(SUM(cost),0) cost, COALESCE(SUM(baseline_cost),0) baseline, "
            "COALESCE(SUM(source != 'model'),0) cache_hits, COALESCE(SUM(status != 'ok'),0) errors, "
            "COALESCE(SUM(status = 'ok' AND attempts > 1),0) rescued, COALESCE(SUM(prompt_tokens),0) prompt_tokens, "
            "COALESCE(SUM(output_tokens),0) output_tokens, AVG(feedback) feedback, "
            "AVG(expected_quality) quality, AVG(baseline_quality) baseline_quality"
        )

        def group(expr: str, order: str = "cost DESC") -> list[dict]:
            return self.query(f"SELECT {expr} key, {agg} FROM requests WHERE {where} GROUP BY 1 ORDER BY {order}", args)

        lat = [
            r["latency_ms"]
            for r in self.query(
                f"SELECT latency_ms FROM requests WHERE {where} AND status = 'ok' ORDER BY latency_ms", args
            )
        ]
        return {
            "totals": self.query(f"SELECT {agg} FROM requests WHERE {where}", args)[0],
            "latency_ms": {
                p: lat[min(int(len(lat) * q), len(lat) - 1)] if lat else None for p, q in (("p50", 0.5), ("p95", 0.95))
            },
            "by_day": group("date(ts, 'unixepoch')", "key"),
            "by_model": group("CASE WHEN source = 'model' THEN model ELSE 'cache' END"),
            "by_team": group("team"),
            "by_task": group("task"),
            "by_day_model": self.query(
                "SELECT date(ts, 'unixepoch') day, CASE WHEN source = 'model' THEN model ELSE 'cache' END model, "
                f"COUNT(*) requests, SUM(cost) cost FROM requests WHERE {where} GROUP BY 1, 2 ORDER BY 1",
                args,
            ),
        }
