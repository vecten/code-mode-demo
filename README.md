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

The company descriptions come from the YC mirror at yc-oss.github.io, which has no licence. Everything that holds
descriptions is therefore generated locally and gitignored: `data/raw/`, `data/companies.db`,
`data/live_profiles.json`, `data/scores_cache.json` and `demo1/companies.csv`. The input is
`../decisions-demo/data/companies.jsonl`; pass another path as the first argument to `build.py`.

```sh
uv sync
uv run python data/build.py                                          # 1. DB, profiles, demo1/companies.csv (downloads the mirror once)
uv run --env-file .env python measure/ground_truth.py demo1          # 2. 300 live Jev scores -> data/scores_cache.json
uv run python data/build.py --ensure-demo1-dead                      # 3. plant dead/redirected sites in the Demo 1 top 20
uv run --env-file .env python measure/ground_truth.py demo1          # 4. final answer -> measure/ground_truth_demo1.json
uv run pytest -q                                                     # no network
```

Step 3 uses the cached scores and makes sure at least 3 of the top 20 are not live, with 2 of them in the top 10, so
"the 10 best live companies" differs from the plain top 10. It is deterministic given the cache. A later plain
`build.py` run (without the flag) removes the planted sites again, so always pass `--ensure-demo1-dead` once
`data/scores_cache.json` exists.

Jev is not fully deterministic: across runs about half the scores move, by up to 0.06, so ranks near the top-20
and top-10 cut-offs can swap. Compare an answer with the ground truth by set overlap, not exact order.

## Running demo 1

Do not start Claude Code inside the repo's `demo1/`: from there a session can `cd ..` and read the answer
(`measure/ground_truth_demo1.json`), the tool code or `.env`. A check run did exactly that. Stage the folder
outside the repo instead:

    uv run python measure/stage_demo1.py            # writes ~/yc-scoring/{companies.csv,.mcp.json}
    cd ~/yc-scoring && CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1 claude --permission-mode auto --model claude-opus-5-5

`measure/claude_sessions.py` flags any run whose tool inputs touch the repo, so a run that peeked is visible in the results.
