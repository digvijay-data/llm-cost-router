"""Turn the downloaded prompts into numbers, so training and tests never need the question text."""

import json
from pathlib import Path

import numpy as np

from costrouter.embed import get_embedder
from costrouter.features import feature_matrix

DATA = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    rows = [json.loads(line) for line in (DATA / "raw" / "prompts.jsonl").read_text().splitlines()]
    texts = [r["text"] for r in rows]
    np.savez_compressed(
        DATA / "helm_features.npz",
        qid=np.array([r["qid"] for r in rows]),
        embedding=get_embedder().encode(texts).astype(np.float16),
        text=feature_matrix(texts),
    )
    print(f"{len(rows)} prompts embedded")


if __name__ == "__main__":
    main()
