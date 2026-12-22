# Deployment

## Static dashboard demo (free, GitHub Pages)

1. In the repo, open **Settings > Pages** and set **Source** to **GitHub Actions**.
2. Open **Actions > Dashboard demo > Run workflow**.
3. The demo appears at `https://digvijay-data.github.io/llm-cost-router/`.

The static page shows the simulated month and six ready-made prompts. Typing your own prompt needs the gateway.

## Gateway in Docker

```bash
cp .env.example .env      # fill in the keys you have and an admin token
docker build -t llm-cost-router .
docker run -d -p 8000:8000 --env-file .env -v router-state:/state \
  -v "$PWD/config/gateway.yaml:/app/config/gateway.yaml:ro" llm-cost-router
```

## Before production

- Put HTTPS in front of it (Caddy, nginx or your cloud's load balancer).
- Give each team its own key. Only the key's hash is stored.
- Check `config/models.yaml` against the providers' price pages. Prices change often.
- Run one process per database. Budgets are enforced inside that process.
- Prompts and answers are kept in memory for the cache (24 hours) and never written to disk.
