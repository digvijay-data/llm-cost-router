"""Fit the quality and answer-length predictors on real HELM outcomes, and benchmark the router.

python -m costrouter.train            # refit costrouter/predictor.npz
python -m costrouter.train benchmark  # cross-validated benchmark -> docs/benchmark.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ROOT / "data" / "helm_outcomes.csv.gz"
FEATURES = ROOT / "data" / "helm_features.npz"
MODEL_PATH = Path(__file__).with_name("predictor.npz")
ALPHAS = (300, 1000, 3000, 10000, 30000)
ANSWER_VALUES = np.geomspace(0.0003, 3.0, 60)  # dollars one fully correct answer is worth
TOP = "claude-sonnet-4-5"  # the most expensive (and best) model in the benchmark pool


def design(embedding: np.ndarray, text: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Embedding dimensions scaled to about half the weight of each standardised text signal."""
    return np.hstack([embedding * np.sqrt(embedding.shape[1]) * 0.5, (text - mean) / std])


def ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    xm, ym = x.mean(0), y.mean(0)
    xc = x - xm
    coef = np.linalg.solve(xc.T @ xc + alpha * np.eye(x.shape[1]), xc.T @ (y - ym))
    return coef, ym - xm @ coef


class Data:
    """Questions x models matrices of quality, input tokens and output tokens."""

    def __init__(self) -> None:
        z = np.load(FEATURES)
        self.qid = z["qid"]
        self.embedding = z["embedding"].astype(np.float64)
        self.text = z["text"].astype(np.float64)
        self.scenario = np.array([q.split("/")[0] for q in self.qid])
        d = pd.read_csv(OUTCOMES)
        # Some HELM runs did not record output tokens: convert characters with the scenario's ratio.
        known = d[d.out_tokens > 0].groupby("scenario")[["out_chars", "out_tokens"]].sum()
        per_token = d.scenario.map(known.out_chars / known.out_tokens)
        d["out"] = np.where(d.out_tokens > 0, d.out_tokens, d.out_chars / per_token)
        self.models = sorted(d.model.unique())
        self.quality, self.tokens_in, self.tokens_out = (
            d.pivot(index="qid", columns="model", values=c).loc[self.qid, self.models].to_numpy()
            for c in ("quality", "in_tokens", "out")
        )


def fit(data: Data, rows: np.ndarray, alpha: float) -> dict[str, np.ndarray]:
    mean, std = data.text[rows].mean(0), data.text[rows].std(0) + 1e-6
    x = design(data.embedding[rows], data.text[rows], mean, std)
    q_coef, q_bias = ridge(x, data.quality[rows], alpha)
    logs = np.log1p(data.tokens_out[rows])
    t_coef, t_bias = ridge(x, logs, 3000)
    # exp(mean of logs) underestimates the mean: rescale so that average tokens match.
    smear = data.tokens_out[rows].mean(0) / np.expm1(x @ t_coef + t_bias).mean(0)
    return dict(mean=mean, std=std, q_coef=q_coef, q_bias=q_bias, t_coef=t_coef, t_bias=t_bias, smear=smear)


def predict(p: dict, embedding: np.ndarray, text: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = design(embedding, text, p["mean"], p["std"])
    quality = np.clip(x @ p["q_coef"] + p["q_bias"], 0, 1)
    tokens = np.expm1(np.clip(x @ p["t_coef"] + p["t_bias"], 0, 10)) * p["smear"]
    return quality, np.maximum(tokens, 1)


def train() -> None:
    data = Data()
    params = fit(data, np.arange(len(data.qid)), alpha=3000)
    np.savez_compressed(
        MODEL_PATH, models=np.array(data.models), **{k: v.astype(np.float32) for k, v in params.items()}
    )
    print(f"saved {MODEL_PATH.name}: {len(data.models)} model profiles, {len(data.qid)} questions")


# --------------------------------------------------------------------------- benchmark


def folds(groups: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    """k random folds with the same mix of scenarios in each."""
    rng = np.random.default_rng(seed)
    label = np.empty(len(groups), int)
    for g in np.unique(groups):
        idx = rng.permutation(np.flatnonzero(groups == g))
        label[idx] = np.arange(len(idx)) % k
    return [np.flatnonzero(label == i) for i in range(k)]


def choose(quality: np.ndarray, cost: np.ndarray, value: float) -> np.ndarray:
    return (quality * value - cost).argmax(1)


class Benchmark:
    def __init__(self) -> None:
        self.data = d = Data()
        prices = yaml.safe_load((ROOT / "config" / "benchmark_prices.yaml").read_text())
        self.pool = list(prices)
        self.cols = [d.models.index(m) for m in self.pool]
        self.p_in = np.array([prices[m]["input"] for m in self.pool]) / 1e6
        self.p_out = np.array([prices[m]["output"] for m in self.pool]) / 1e6
        self.q = d.quality[:, self.cols]
        self.cost = d.tokens_in[:, self.cols] * self.p_in + d.tokens_out[:, self.cols] * self.p_out
        self.top = self.pool.index(TOP)

    def estimates(self, train: np.ndarray, test: np.ndarray, alpha: float):
        d = self.data
        quality, tokens = predict(fit(d, train, alpha), d.embedding[test], d.text[test])
        # Input length is known before the call, so using it is fair. Output length is predicted.
        cost = d.tokens_in[test][:, self.cols] * self.p_in + tokens[:, self.cols] * self.p_out
        return quality[:, self.cols], cost

    def tune(self, train: np.ndarray, seed: int, drop: float) -> tuple[float, float]:
        """Inner cross-validation: cheapest (alpha, answer value) within `drop` of the top model."""
        best = (np.inf, ALPHAS[-1], ANSWER_VALUES[-1])
        for alpha in ALPHAS:
            q_hat, c_hat = np.empty((len(train), len(self.pool))), np.empty((len(train), len(self.pool)))
            for part in folds(self.data.scenario[train], 4, seed):
                rest = np.setdiff1d(np.arange(len(train)), part)
                q_hat[part], c_hat[part] = self.estimates(train[rest], train[part], alpha)
            for value in ANSWER_VALUES:
                pick = choose(q_hat, c_hat, value)
                q, c = self.q[train, pick].mean(), self.cost[train, pick].mean()
                if q >= self.q[train, self.top].mean() - drop and c < best[0]:
                    best = (c, alpha, value)
        return best[1], best[2]

    def nested(self, drop: float, seed: int = 0) -> np.ndarray:
        """Each question is routed by a router that never saw it, tuned without seeing it either."""
        pick = np.empty(len(self.q), int)
        everything = np.arange(len(self.q))
        for i, test in enumerate(folds(self.data.scenario, 5, seed)):
            train = np.setdiff1d(everything, test)
            alpha, value = self.tune(train, seed + i, drop)
            pick[test] = choose(*self.estimates(train, test, alpha), value)
        return pick

    def summary(self, pick: np.ndarray, seed: int = 0) -> dict:
        i = np.arange(len(pick))
        q, c = self.q[i, pick], self.cost[i, pick]
        q0, c0 = self.q[:, self.top], self.cost[:, self.top]
        boot = np.random.default_rng(seed).integers(0, len(pick), (2000, len(pick)))
        dq = (q - q0)[boot].mean(1)
        save = 1 - c[boot].mean(1) / c0[boot].mean(1)
        return {
            "quality": round(q.mean(), 4),
            "usd_per_1k": round(c.mean() * 1000, 3),
            "quality_vs_top": round((q - q0).mean(), 4),
            "quality_vs_top_ci95": np.percentile(dq, [2.5, 97.5]).round(4).tolist(),
            "saving": round(1 - c.mean() / c0.mean(), 4),
            "saving_ci95": np.percentile(save, [2.5, 97.5]).round(4).tolist(),
            "share": {m: round(float((pick == j).mean()), 4) for j, m in enumerate(self.pool)},
        }

    def frontier(self, q_hat: np.ndarray, c_hat: np.ndarray) -> list[dict]:
        i, out = np.arange(len(q_hat)), []
        for value in ANSWER_VALUES:
            pick = choose(q_hat, c_hat, value)
            out.append(
                {
                    "answer_value": round(float(value), 5),
                    "usd_per_1k": round(self.cost[i, pick].mean() * 1000, 4),
                    "quality": round(self.q[i, pick].mean(), 4),
                }
            )
        return out

    def run(self) -> dict:
        d, n = self.data, len(self.q)
        q_hat, c_hat = np.empty_like(self.q), np.empty_like(self.cost)
        for test in folds(d.scenario, 5, 0):
            q_hat[test], c_hat[test] = self.estimates(np.setdiff1d(np.arange(n), test), test, 3000)

        # A stronger baseline than "one model": for each benchmark, always use its best-value model.
        # It is told which benchmark a question came from, which a real gateway never knows.
        table_q, table_c = np.empty_like(self.q), np.empty_like(self.cost)
        for test in folds(d.scenario, 5, 0):
            train = np.setdiff1d(np.arange(n), test)
            for s in np.unique(d.scenario):
                a, b = train[d.scenario[train] == s], test[d.scenario[test] == s]
                table_q[b], table_c[b] = self.q[a].mean(0), self.cost[a].mean(0)

        unseen = {}
        for s in np.unique(d.scenario):
            test, train = np.flatnonzero(d.scenario == s), np.flatnonzero(d.scenario != s)
            pick = np.full(n, self.top)
            alpha, value = self.tune(train, 0, 0.01)
            pick[test] = choose(*self.estimates(train, test, alpha), value)
            q, c = self.q[test, pick[test]].mean(), self.cost[test, pick[test]].mean()
            unseen[s] = {
                "questions": len(test),
                "quality": round(q, 4),
                "top_quality": round(self.q[test, self.top].mean(), 4),
                "saving": round(1 - c / self.cost[test, self.top].mean(), 4),
            }
        return {
            "questions": n,
            "top_model": TOP,
            "single_models": {
                m: {"quality": round(self.q[:, j].mean(), 4), "usd_per_1k": round(self.cost[:, j].mean() * 1000, 3)}
                for j, m in enumerate(self.pool)
            },
            "router_match_top": self.summary(self.nested(0.0)),
            "router_1pt_drop": self.summary(self.nested(0.01)),
            "router_3pt_drop": self.summary(self.nested(0.03)),
            "unseen_task_type": unseen,
            "frontier": {
                "router": self.frontier(q_hat, c_hat),
                "knows_benchmark": self.frontier(table_q, table_c),
                "oracle": self.frontier(self.q, self.cost),
            },
        }


def main() -> None:
    if sys.argv[1:] == ["benchmark"]:
        result = Benchmark().run()
        (ROOT / "docs").mkdir(exist_ok=True)
        (ROOT / "docs" / "benchmark.json").write_text(json.dumps(result, indent=1))
        print(json.dumps({k: v for k, v in result.items() if k != "frontier"}, indent=1))
    else:
        train()


if __name__ == "__main__":
    main()
