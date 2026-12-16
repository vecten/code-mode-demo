# code-mode-demo

Talk demo: Claude Code's Code Mode (Claude writes JavaScript that calls tools, MCP tools included, from inside a
script) against normal tool calling.

- `tagreview/tools.py`: tool code. `score(text, label)` asks the decision model Jev (TypeSafe, via Pydantic AI)
  "Does this company operate in or build {label}?" and returns P(yes). `site_status(url)` looks the site up in
  `data/live_profiles.json`.
- `mcp_server.py`: MCP stdio server `yc` exposing `score` and `site_status`. Jev calls are bounded at 16 at a time
  and scores are never cached.
- `demo1/`: where the presenter starts Claude Code for Demo 1. `.mcp.json` starts the server with the repo-root
  `.env`, so `TYPESAFE_API_KEY` reaches the server process and nothing else.
- `measure/ground_truth.py`: the reference answer, computed in plain Python with the same `score`.

## Data and build order

The companies are 500 YC companies, listed by slug in `data/companies.txt`. Their details come from the
[yc-oss mirror](https://github.com/yc-oss/api), which republishes the public YC company directory as JSON every
day. `data/fetch.py` downloads two daily snapshots of it, pinned by commit and checked against a SHA-256, so every
clone builds the same data:

- **profiles, 4 Oct 2026:** name, one-liner, long description, industry, batch.
- **sites, 14 Dec 2026:** website, status, launch date.

The mirror has no licence, so everything that holds descriptions is generated locally and gitignored: `data/raw/`,
`data/companies.db`, `data/live_profiles.json`, `data/scores_cache.json` and `demo1/companies.csv`.

A new clone builds without any API key:

```sh
uv sync
uv run python data/build.py        # downloads the snapshots on first use, then writes the DB, profiles and demo1/companies.csv
uv run pytest -q                   # no network
```

`build.py` applies the demo 1 planted dead sites from `data/demo1_planted.json`, and the reference answer is
committed in `measure/ground_truth_demo1.json`. So the build gives the exact data that the recorded runs used.

To score again with the decision model (needs `TYPESAFE_API_KEY` in `.env`; run outside the Claude Code sandbox):

```sh
uv run --env-file .env python measure/ground_truth.py demo1          # 300 live Jev scores -> data/scores_cache.json, measure/ground_truth_demo1.json
uv run python data/build.py --ensure-demo1-dead                      # only to pick new planted sites: rewrites data/demo1_planted.json
```

`--ensure-demo1-dead` makes sure at least 3 of the top 20 are not live, with 2 of them in the top 10, so "the 10 best
live companies" differs from the plain top 10. It is deterministic for a given scores cache, but Jev scores move
between runs, so it can pick different sites. Rerun the ground truth after it, and commit both files together.

Jev is not fully deterministic: across runs about half the scores move, by up to 0.06, so ranks near the top-20
and top-10 cut-offs can swap. Compare an answer with the ground truth by set overlap, not exact order.

## Running demo 1

Do not start Claude Code inside the repo's `demo1/`: from there a session can `cd ..` and read the answer
(`measure/ground_truth_demo1.json`), the tool code or `.env`. A check run did exactly that. Stage the folder
outside the repo instead:

    uv run python measure/stage_demo1.py            # writes ~/yc-scoring/{companies.csv,.mcp.json}
    cd ~/yc-scoring && CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1 claude --permission-mode auto --model claude-opus-5-5

`measure/claude_sessions.py` flags any run whose tool inputs touch the repo, so a run that peeked is visible in the results.
