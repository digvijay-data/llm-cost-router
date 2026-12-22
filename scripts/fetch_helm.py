"""Download per-question outcomes of real models from Stanford CRFM's public HELM bucket.

Writes data/raw/prompts.jsonl (question text, git-ignored) and data/helm_outcomes.csv.gz
(numbers only: quality, tokens and latency per model and question).

HELM encrypts GPQA to keep it out of training sets, so GPQA is deliberately not used.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o"
FILES = "https://storage.googleapis.com/crfm-helm-public/"
SCENARIOS = {  # scenario -> (metric, scale to 0..1)
    "mmlu_pro": ("chain_of_thought_correctness", lambda v: v),
    "omni_math": ("omni_math_accuracy", lambda v: v),
    "ifeval": ("ifeval_strict_accuracy", lambda v: v),
    "wildbench": ("wildbench_score_rescaled", lambda v: v),  # LLM-judge score, 1..10 -> 0..1
}
MODELS = {  # HELM name -> short name
    "ibm_granite-4.0-micro": "granite-4.0-micro",
    "google_gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
    "openai_gpt-4.1-nano-2025-04-14": "gpt-4.1-nano",
    "openai_gpt-4.1-mini-2025-04-14": "gpt-4.1-mini",
    "openai_gpt-4.1-2025-04-14": "gpt-4.1",
    "anthropic_claude-haiku-4-5-20251001": "claude-haiku-4-5",
    "anthropic_claude-sonnet-4-5-20250929": "claude-sonnet-4-5",
    "deepseek-ai_deepseek-v3": "deepseek-v3",
    "openai_gpt-5-mini-2025-08-07": "gpt-5-mini",
    "google_gemini-3-pro-preview": "gemini-3-pro",
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def list_runs(version: str) -> list[str]:
    prefix = f"capabilities/benchmark_output/runs/{version}/"
    query = urllib.parse.urlencode({"delimiter": "/", "prefix": prefix, "maxResults": 1000})
    return json.loads(fetch(f"{LIST}?{query}")).get("prefixes", [])


def load(run: str, name: str):
    return json.loads(fetch(FILES + urllib.parse.quote(run + name)))


def prompt_text(instance: dict) -> str:
    inp = instance["input"]
    text = inp.get("text") or "\n".join(m["content"] for m in inp.get("messages", []))
    options = [r["output"]["text"] for r in instance.get("references", [])]
    if len(options) > 1:  # multiple choice: the options are part of what the model sees
        text += "\n" + "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(options))
    return text


def main() -> None:
    with ThreadPoolExecutor(8) as pool:
        runs = [r for rs in pool.map(list_runs, [f"v1.{i}.0" for i in range(16)]) for r in rs]
        jobs = {}
        for run in runs:
            name = run.rstrip("/").split("/")[-1]
            scenario = re.split(r"[:,]", name)[0]
            model = re.search(r"model=([^,]+)", name)
            if scenario in SCENARIOS and model and model[1] in MODELS:
                jobs[scenario, MODELS[model[1]]] = run  # later release wins

        prompts = {}
        for scenario in SCENARIOS:
            for inst in load(jobs[scenario, "gpt-4.1-mini"], "instances.json"):
                prompts[f"{scenario}/{inst['id']}"] = prompt_text(inst)

        def outcomes(job):
            (scenario, model), run = job
            metric, scale = SCENARIOS[scenario]
            rows = []
            for p in load(run, "display_predictions.json"):
                s, qid = p["stats"], f"{scenario}/{p['instance_id']}"
                if metric not in s or qid not in prompts:
                    continue
                rows.append(
                    [
                        qid,
                        scenario,
                        model,
                        round(scale(s[metric]), 4),
                        int(s.get("num_prompt_tokens") or 0) or len(prompts[qid]) // 4,
                        int(s.get("num_output_tokens") or 0),
                        len(p["predicted_text"]),
                        round(s.get("inference_runtime") or 0, 2),
                    ]
                )
            return rows

        rows = [r for rs in pool.map(outcomes, jobs.items()) for r in rs]

    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "prompts.jsonl", "w") as f:
        for qid, text in sorted(prompts.items()):
            f.write(json.dumps({"qid": qid, "text": text}) + "\n")
    with gzip.open(ROOT / "data" / "helm_outcomes.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "scenario", "model", "quality", "in_tokens", "out_tokens", "out_chars", "latency_s"])
        w.writerows(sorted(rows))
    print(f"{len(prompts)} prompts, {len(rows)} outcomes, {len(jobs)} runs")


if __name__ == "__main__":
    main()
