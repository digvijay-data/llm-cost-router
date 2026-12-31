"""Answer cache: exact match first, then meaning match with guards against look-alike questions.

Embeddings call "cancel order 4411" and "cancel order 4417" nearly identical. Serving one answer for
the other is worse than paying for a new one, so a semantic hit must also pass `differs`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

_NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
# Hinglish and Hindi are included. Hindi has no \b here: its vowel signs do not count as word characters.
_PERSONAL = re.compile(
    r"\b(my|mine|me|i|i'm|i've|we|our|us|mera|meri|mere|mujhe|mujhko|maine|hamara|hamari|hamare|humara|humari|humare)\b"
    r"|मेर[ाीे]|मुझे|मैंने|हमार[ाीे]",
    re.I,
)
# "How do I return an item?" is about anyone, so its answer can be shared.
_GENERIC = re.compile(r"\b((how|where|when) )?(do|can|should|could|would|may) (i|we)\b", re.I)
_VOLATILE = re.compile(
    r"\b(today|tonight|now|current(ly)?|latest|yesterday|tomorrow|this (week|month|year)|right now|live|random"
    r"|aaj|abhi|parso)\b|आज|अभी|परसों",
    re.I,
)
_NEGATIONS = {"not", "no", "never", "without", "cannot", "except", "unless", "none", "neither", "exclude", "excluding"}
_NUMBER_WORDS = dict(
    zip(
        ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"],
        map(str, range(1, 13)),
        strict=True,
    )
)
_OPPOSITES = [
    set(p.split("/"))
    for p in [
        "enable/disable",
        "enabled/disabled",
        "activate/deactivate",
        "increase/decrease",
        "raise/lower",
        "upgrade/downgrade",
        "before/after",
        "min/max",
        "minimum/maximum",
        "buy/sell",
        "add/remove",
        "import/export",
        "start/stop",
        "open/close",
        "encrypt/decrypt",
        "upload/download",
        "first/last",
        "ascending/descending",
        "cheapest/expensive",
        "highest/lowest",
        "largest/smallest",
        "longest/shortest",
        "oldest/newest",
        "pros/cons",
        "advantages/disadvantages",
        "win/lose",
        "accept/reject",
        "allow/block",
        "subscribe/unsubscribe",
        "login/logout",
        "install/uninstall",
        "hot/cold",
        "above/below",
        "inbound/outbound",
        "credit/debit",
        "monthly/yearly",
        "monthly/annual",
        "daily/weekly",
        "weekly/monthly",
        "input/output",
        "sender/receiver",
        "buyer/seller",
        "employee/employer",
        "domestic/international",
        "male/female",
        "left/right",
        "north/south",
        "east/west",
        "morning/evening",
        "public/private",
        "refund/exchange",
        "pause/resume",
        "create/delete",
        "on/off",
        "push/pull",
        "read/write",
        "sync/async",
        "synchronous/asynchronous",
        "client/server",
        "frontend/backend",
    ]
]
_STOP = set(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "i",
        "me",
        "my",
        "we",
        "our",
        "you",
        "your",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "from",
        "by",
        "with",
        "and",
        "or",
        "as",
        "so",
        "if",
        "then",
        "than",
        "there",
        "here",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "please",
        "tell",
        "explain",
        "give",
        "show",
        "help",
        "need",
        "want",
        "know",
        "get",
        "have",
        "has",
        "had",
        "about",
        "into",
        "out",
        "up",
        "any",
        "some",
        "just",
        "also",
        "like",
        "way",
        "ways",
        "best",
        "good",
        "make",
        "let",
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank",
    ]
)


def _stem(word: str) -> str:
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _names(text: str) -> set[str]:
    """Capitalised words that do not start a sentence, plus codes such as INV-22 or iPhone."""
    out = set()
    for sentence in re.split(r"[.!?\n]\s*", text):
        for i, w in enumerate(re.findall(r"[A-Za-z][\w+#-]*", sentence)):
            if (i > 0 and w[0].isupper() and w != "I") or any(c.isupper() for c in w[1:]):
                out.add(w.lower())
    return out


def differs(a: str, b: str) -> str | None:
    """A reason why two similar questions need different answers, or None if they look the same."""
    wa, wb = _WORD.findall(a.lower()), _WORD.findall(b.lower())
    numbers = [
        sorted(_NUMBER.findall(t) + [_NUMBER_WORDS[w] for w in ws if w in _NUMBER_WORDS])
        for t, ws in ((a, wa), (b, wb))
    ]
    if numbers[0] != numbers[1]:
        return "numbers"
    sa, sb = set(wa), set(wb)
    negative = [bool(s & _NEGATIONS) or any(w.endswith("n't") for w in s) for s in (sa, sb)]
    if negative[0] != negative[1]:
        return "negation"
    for pair in _OPPOSITES:
        if (sa & pair) and (sb & pair) and (sa & pair) != (sb & pair):
            return "opposites"
    lower_a, lower_b = a.lower(), b.lower()
    # A name counts only if the other question does not mention it in any casing.
    na = {n for n in _names(a) if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", lower_b)}
    nb = {n for n in _names(b) if not re.search(rf"(?<!\w){re.escape(n)}(?!\w)", lower_a)}
    if na and nb:
        return "names"
    # "refund time for UPI payments" / "refund time for card payments": a template with one slot changed.
    # This also refuses some true synonyms. That only costs one model call, a wrong answer costs trust.
    if len(wa) == len(wb) >= 3:
        changed = [(x, y) for x, y in zip(wa, wb, strict=True) if x != y]
        if len(changed) == 1 and not set(changed[0]) & _STOP and _stem(changed[0][0]) != _stem(changed[0][1]):
            return "one word changed"
    ca = [_stem(w) for w in wa if w not in _STOP]
    cb = [_stem(w) for w in wb if w not in _STOP]
    if ca != cb and sorted(ca) == sorted(cb) and len(ca) >= 2 and _swapped(a, b):
        return "word order"
    return None


def _swapped(a: str, b: str) -> bool:
    """'from X to Y' against 'from Y to X': same words, opposite direction."""

    def ends(t: str):
        m = re.search(r"\b(?:from\s+)?(\w+)\s+(?:to|into|over|vs|versus)\s+(\w+)", t.lower())
        return (m[1], m[2]) if m else None

    ea, eb = ends(a), ends(b)
    return bool(ea and eb and ea == eb[::-1])


def cacheable(text: str) -> bool:
    """Questions about 'today' or 'the latest' go stale, so they are never answered from cache."""
    return not _VOLATILE.search(text)


@dataclass
class Hit:
    kind: str  # "exact" or "semantic"
    similarity: float
    response: dict
    question: str


def personal(text: str) -> bool:
    """The answer depends on who asks."""
    return bool(_PERSONAL.search(_GENERIC.sub(" ", text)))


def scope_key(team: str, user: str | None, text: str, context: object) -> str:
    """Answers are shared only inside a team, for the same context, and per user if personal."""
    who = user or "" if personal(text) else ""
    return hashlib.sha256(json.dumps([team, who, context], sort_keys=True, default=str).encode()).hexdigest()


class AnswerCache:
    def __init__(
        self, threshold: float = 0.80, ttl_s: float = 86_400, max_per_scope: int = 5_000, max_total: int = 50_000
    ):
        self.threshold, self.ttl_s, self.max_per_scope, self.max_total = threshold, ttl_s, max_per_scope, max_total
        # Least recently used scope first. Every new conversation opens a scope, so they must be able to leave.
        self._scopes: OrderedDict[str, list[tuple[float, str, dict]]] = OrderedDict()
        self._size = 0
        self._vectors: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _normal(text: str) -> str:
        return " ".join(text.lower().split()).rstrip("?.! ")

    def _expire(self, scope: str, now: float) -> None:
        rows = self._scopes.get(scope)
        if rows and rows[0][0] < now - self.ttl_s:  # rows are in time order
            keep = next((i for i, r in enumerate(rows) if r[0] >= now - self.ttl_s), len(rows))
            self._size -= keep
            if keep == len(rows):
                del self._scopes[scope], self._vectors[scope]
            else:
                self._scopes[scope], self._vectors[scope] = rows[keep:], self._vectors[scope][keep:]

    def get(self, scope: str, text: str, vector: np.ndarray, now: float) -> Hit | None:
        with self._lock:
            self._expire(scope, now)
            rows = self._scopes.get(scope)
            if not rows:
                return None
            self._scopes.move_to_end(scope)
            normal = self._normal(text)
            for _, question, response in reversed(rows):
                if self._normal(question) == normal:
                    return Hit("exact", 1.0, response, question)
            similarity = self._vectors[scope] @ vector
            for i in np.argsort(-similarity)[:5]:
                if similarity[i] < self.threshold:
                    break
                if differs(text, rows[i][1]) is None:
                    return Hit("semantic", float(similarity[i]), rows[i][2], rows[i][1])
        return None

    def put(self, scope: str, text: str, vector: np.ndarray, response: dict, now: float) -> None:
        with self._lock:
            rows = self._scopes.setdefault(scope, [])
            self._scopes.move_to_end(scope)
            rows.append((now, text, response))
            self._size += 1
            old = self._vectors.get(scope)
            self._vectors[scope] = vector[None] if old is None else np.vstack([old, vector])
            if len(rows) > self.max_per_scope:
                self._scopes[scope], self._vectors[scope] = rows[1:], self._vectors[scope][1:]
                self._size -= 1
            while self._size > self.max_total and len(self._scopes) > 1:
                oldest, dropped = self._scopes.popitem(last=False)
                self._size -= len(dropped)
                del self._vectors[oldest]

    def __len__(self) -> int:
        return self._size
