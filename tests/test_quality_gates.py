"""The README's numbers, recomputed. These fail if a change makes routing or caching worse."""

import json

import numpy as np
import pytest
import yaml
from conftest import ROOT

from costrouter.cache_eval import score
from costrouter.train import Benchmark


def test_router_saves_money_without_losing_quality():
    b = Benchmark()
    result = b.summary(b.nested(0.0))
    assert result["saving"] >= 0.70
    assert result["quality_vs_top_ci95"][0] >= -0.01
    published = json.loads((ROOT / "docs" / "benchmark.json").read_text())["router_match_top"]
    assert result["saving"] == pytest.approx(published["saving"], abs=0.01)


def test_semantic_cache_on_heldout_pairs():
    from costrouter.embed import get_embedder

    pairs = yaml.safe_load((ROOT / "data" / "cache_pairs.yaml").read_text())["heldout"]
    s = score(pairs, get_embedder().encode, 0.80, True)
    assert s["hit_rate"] >= 0.70 and s["wrong_hits"] <= 1


def test_embeddings_are_unit_length_and_batch_independent():
    from costrouter.embed import get_embedder

    e = get_embedder()
    texts = ["short", "a much longer sentence about how routers choose between language models " * 3]
    batch = e.encode(texts)
    assert np.allclose(np.linalg.norm(batch, axis=1), 1, atol=1e-5)
    assert np.allclose(batch[0], e.encode(["short"])[0], atol=1e-4)
