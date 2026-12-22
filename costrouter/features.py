"""Cheap text signals that sentence embeddings miss: length, structure, maths, code, constraints."""

from __future__ import annotations

import re

import numpy as np

_PATTERNS = {
    "math": r"\\[a-z]+|\$[^$]+\$|[=<>≤≥^√∑∫]|\b(prove|integral|theorem|equation|probability)\b",
    "code": r"```|\b(def|class|function|SELECT|import|return|const|var|public|void)\b|[{};]\s*$",
    "options": r"^[A-J][.)]\s",
    "format": r"\b(json|table|csv|bullet|markdown|format|uppercase|lowercase|paragraphs?|sentences?|words)\b",
    "constraint": r"\b(must|exactly|at least|at most|do not|don't|without|only|no more than|avoid)\b",
    "reasoning": r"\b(why|how many|how much|derive|calculate|compute|determine|explain|compare|analy[sz]e|design|debug)\b",  # noqa: E501
    "creative": r"\b(story|poem|essay|write|song|character|scene|dialogue)\b",
    "extract": r"\b(extract|classify|categor|label|translate|summari[sz]e|sentiment|rewrite)\w*",
}
_COMPILED = {k: re.compile(v, re.I | re.M) for k, v in _PATTERNS.items()}
NAMES = ["log_chars", "log_lines", "digit_ratio", "upper_ratio", "non_ascii", "questions", *_PATTERNS]


def text_features(text: str) -> np.ndarray:
    n = max(len(text), 1)
    base = [
        np.log1p(len(text)),
        np.log1p(text.count("\n")),
        sum(c.isdigit() for c in text) / n,
        sum(c.isupper() for c in text) / n,
        sum(ord(c) > 127 for c in text) / n,
        min(text.count("?"), 5),
    ]
    return np.array([*base, *(np.log1p(len(p.findall(text))) for p in _COMPILED.values())], dtype=np.float32)


def feature_matrix(texts: list[str]) -> np.ndarray:
    return np.stack([text_features(t) for t in texts])
