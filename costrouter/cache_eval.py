"""Score the semantic cache on hand-written pairs: python -m costrouter.cache_eval"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from .cache import AnswerCache, cacheable, differs
from .embed import get_embedder

ROOT = Path(__file__).resolve().parents[1]


def score(split: dict, embed, threshold: float, guards: bool) -> dict:
    counts = {}
    for label in ("same", "different"):
        served = []
        for a, b in split[label]:
            va, vb = embed([a, b])
            hit = float(va @ vb) >= threshold
            if guards:
                hit = hit and differs(a, b) is None and cacheable(a) and cacheable(b)
            if hit:
                served.append((a, b))
        counts[label] = served
    return {
        "hit_rate": round(len(counts["same"]) / len(split["same"]), 3),
        "wrong_hits": len(counts["different"]),
        "wrong_hit_rate": round(len(counts["different"]) / len(split["different"]), 3),
        "wrong": counts["different"],
    }


def main() -> None:
    pairs = yaml.safe_load((ROOT / "data" / "cache_pairs.yaml").read_text())
    embed, default = get_embedder().encode, AnswerCache().threshold
    result = {"threshold": default}
    for name, split in pairs.items():
        result[name] = {
            "pairs": len(split["same"]) + len(split["different"]),
            "similarity_only": score(split, embed, default, False),
            "with_guards": score(split, embed, default, True),
        }
        if name == "dev":
            for t in (0.70, 0.75, 0.80, 0.86, 0.90, 0.94):
                a, b = score(split, embed, t, False), score(split, embed, t, True)
                print(
                    f"dev t={t:.2f}  similarity only: hits {a['hit_rate']:.0%}, wrong {a['wrong_hit_rate']:.0%}"
                    f"   with guards: hits {b['hit_rate']:.0%}, wrong {b['wrong_hit_rate']:.0%} {b['wrong']}"
                )
    (ROOT / "docs" / "cache_eval.json").write_text(json.dumps(result, indent=1))
    for name in pairs:
        for kind in ("similarity_only", "with_guards"):
            r = result[name][kind]
            print(
                f"{name:8} {kind:16} hits {r['hit_rate']:.0%}  wrong hits {r['wrong_hits']} ({r['wrong_hit_rate']:.0%})"
            )


if __name__ == "__main__":
    main()
