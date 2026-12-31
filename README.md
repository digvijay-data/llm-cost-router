# LLM Cost Router

[![CI](https://github.com/digvijay-data/llm-cost-router/actions/workflows/ci.yml/badge.svg)](https://github.com/digvijay-data/llm-cost-router/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A gateway that sends every LLM request to the cheapest model that can handle it.** Change one line in
your app (`base_url`) and it picks the model, reuses earlier answers, enforces team budgets, survives
provider outages and shows how much you saved.

![Demo](docs/screenshots/demo.gif)

## The result

Tested on **3,541 benchmark questions with real answers from 8 real models**, published by Stanford's
[HELM](https://crfm.stanford.edu/helm/) project:

| Setup | Quality | Cost per 1,000 questions | Saving |
|---|---:|---:|---:|
| Always Claude Sonnet 4.5 (best single model) | 0.773 | $14.83 | |
| Always GPT-4.1 | 0.731 | $8.55 | 42% |
| Always Claude Haiku 4.5 | 0.737 | $5.01 | 66% |
| **Router, tuned to match the best model** | **0.775** | **$4.02** | **73%** (95% CI 71 to 74) |
| Router, up to 1 point lower allowed | 0.764 | $3.02 | 80% |
| Router, up to 3 points lower allowed | 0.744 | $1.91 | 87% |

The quality difference to the best model is +0.2 points (95% CI -0.7 to +1.1). Every question was routed
by a model that had not seen it, and the settings were chosen without looking at it either (nested
cross-validation).

![Benchmark](docs/screenshots/benchmark.png)

## The problem

Most teams send every request to one strong model because choosing per request is hard. So "What are your
delivery hours?" costs the same per token as a system design question. Prices differ by up to 40x between
models, they change by date, time of day and prompt length, and a cheap model with long answers can cost
more than an expensive one with short answers.

## How it works

```mermaid
flowchart LR
  app[Your app<br/>OpenAI SDK] --> gate[Gateway<br/>team key]
  gate --> cache{Answer cache<br/>exact, then meaning}
  cache -- "hit: free" --> app
  cache -- miss --> budget{Team budget}
  budget -- over limit --> stop[Block, or<br/>local models only]
  budget -- ok --> router[Router<br/>quality x value - cost]
  helm[(35,410 real outcomes<br/>Stanford HELM)] -. trains .-> router
  prices[(Price book<br/>dates, peak hours)] --> router
  router --> send[Call best model]
  send -- error --> next[Next model,<br/>other provider]
  send -- broken JSON --> better[A better model]
  send --> ledger[(Ledger)]
  ledger --> dash[Savings dashboard]
  ledger -. feedback, real lengths .-> router
```

1. **Predict.** A small model, trained on 35,410 real outcomes, estimates how well each LLM will answer
   this prompt and how long the answer will be. It runs on the CPU, and the whole gateway adds about 5 ms.
2. **Decide.** You say what a correct answer is worth, for example $0.10. The router picks the model with
   the highest `quality x value - cost`. That one business number replaces a pile of routing rules.
3. **Learn.** Thumbs up or down, broken JSON and real answer lengths correct the estimates over time.

| Feature | What it does |
|---|---|
| Drop-in API | OpenAI chat format with streaming, tool calls and images, translated for each provider. OpenAI, Claude, Gemini, DeepSeek and local models (Docker Model Runner, Ollama, vLLM, llama.cpp) |
| Price book | Handles announced price changes, peak hours, long-prompt rates and prompt-cache rates |
| Conversation aware | Switching models loses the provider's prompt cache. The router counts that cost before it switches |
| Answer cache | Matches by meaning, with guards so "order 4411" never gets the answer for "order 4417". Personal questions, in English or Hinglish, are kept per user, and not cached when the request names no `user` |
| Budgets | Daily and monthly, per team. Cheaper models from 80%, then block or local models only. Money is reserved before each call, so parallel requests cannot overspend together |
| Fallback | A failing model is retried on another provider and paused after 3 failures |
| Escalation | If the answer breaks your JSON schema, a better model gets the request |
| Reports | Dashboard, JSON API and Prometheus metrics |

## Quick start

```bash
git clone https://github.com/digvijay-data/llm-cost-router && cd llm-cost-router
pip install -r requirements.txt
python -m costrouter demo          # no API keys needed, open http://localhost:8000
```

The first start downloads an 80 MB embedding model. Then use the client you already have:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="demo-key")
r = client.chat.completions.create(
    model="auto",  # or "auto:economy", "auto:quality", or a model name to pin it
    messages=[{"role": "user", "content": "What is GST?"}],
)
print(r.model, r.model_dump()["routing"])
```

### With real models

```bash
export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...  COSTROUTER_ADMIN_TOKEN=choose-one
export LOCAL_BASE_URL=http://localhost:12434/engines/v1   # optional: Docker Model Runner
python -m costrouter key           # create a team key, paste its hash into config/gateway.yaml
python -m costrouter serve
```

Only providers with a key are used. Or run `docker build -t llm-cost-router .` and
`docker run -p 8000:8000 --env-file .env llm-cost-router`. More in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

| Endpoint | Purpose |
|---|---|
| `POST /v1/chat/completions` | Chat. Headers: `x-router-policy`, `x-router-cache: off` |
| `POST /v1/route` | Explains the decision without calling a model |
| `POST /v1/feedback` | `{"id": "...", "score": 0 to 1}` |
| `GET /api/report`, `GET /metrics` | Savings report, Prometheus metrics (admin token) |

## Dashboard

![Overview](docs/screenshots/overview.png)
![Playground](docs/screenshots/playground.png)

The demo traffic is **simulated**: 11,163 requests over 30 days from a fictional grocery company, routed by
the real engine at the prices of 22 December 2026. It costs $36.69 instead of $164.40. The router's own
quality estimate for that mix is 0.80, against 0.89 for the frontier model on everything, so that saving is
a trade the teams chose, not a free lunch. For measured quality, use the benchmark above.

## Semantic cache accuracy

100 hand-written question pairs, half of them traps such as "enable" and "disable":

| Held-out pairs (25 same, 25 traps) | Same question found | Wrong answers served |
|---|---:|---:|
| Similarity only | 76% | 15 of 25 |
| **With guards** (first run) | **76%** | **1 of 25** |

The one miss ("turn on" and "turn off" notifications) is fixed since. The table keeps the first result,
because a held-out set stops being held out once you fix what it found.

## Limits, honestly

- **New kinds of questions.** With a whole benchmark removed from training, the router still saved 74 to 89%,
  but quality fell by 1 to 14 points. The worst case was exam questions (MMLU-Pro, 0.73 instead of 0.87).
  If your traffic is unusual, start with a high answer value and send feedback.
- **Today's models are not in the benchmark.** HELM has no results for the December 2026 models yet, so each
  starts from an older model's measured profile. Those starting points are assumptions, listed in
  [config/models.yaml](config/models.yaml).
- **Mostly knowing the task.** A lookup table that is told which benchmark a question came from does about
  as well as the router. The router's job is to work that out from the text alone.
- **Token counts.** HELM did not record output tokens for 2 of the 8 models. They are estimated from length.
- **Local model cost** in the benchmark is an estimate for a rented GPU, not a bill.
- **What was tested live.** The full path ran against a real local model (Granite 4.0 Micro) with the OpenAI
  client. The cloud adapters are tested against fake servers with each provider's format, not real accounts.
- **Forced tool calls.** Some Claude models refuse a request that forces one particular tool, so the router
  leaves them out for those requests.
- The answer cache lives in memory, so run one process per database. Learned corrections survive a restart.

## Project layout

```
costrouter/   router, price book, cache, budgets and ledger, providers, API, training and benchmark
config/       models and prices, teams and budgets
dashboard/    plain HTML, CSS and JavaScript, also works as a static page
data/         outcomes, embeddings (no question text), cache pairs, simulated traffic
tests/        101 tests, including gates that recompute the numbers above
```

```bash
pytest -q                               # tests and quality gates
python -m costrouter.train benchmark    # reproduce the benchmark in about 10 seconds
python -m costrouter.cache_eval         # reproduce the cache table
python -m costrouter.simulate           # replay the simulated month
python scripts/fetch_helm.py            # download the outcomes again from HELM
```

## Tech stack

Python, FastAPI, NumPy, ONNX Runtime (MiniLM embeddings), SQLite, Anthropic SDK, httpx, vanilla JavaScript,
Docker, GitHub Actions.

## Data and licence

Outcomes come from the public [HELM Capabilities](https://crfm.stanford.edu/helm/capabilities/latest/) results by
Stanford CRFM, covering MMLU-Pro, Omni-MATH, IFEval and WildBench. This repo stores scores and embeddings, not
the questions. Code: [MIT](LICENSE).

Built by [Digvijay](https://github.com/digvijay-data).
