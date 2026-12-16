# code-mode-demo

Talk demo: Claude Code's Code Mode (Claude writes JavaScript that calls tools, MCP tools included, from inside a
script) against normal tool calling.

- `tagreview/tools/`: tool code shared by both demos, one module per concern. `jev.py` runs the decision model Jev
  (TypeSafe, via Pydantic AI) with retries and tallies its cost. `scoring.py` has `score(text, label)`, which asks
  Jev "Does this company operate in or build {label}?" and returns P(yes). `classify.py` has `classify_domain`, where
  Jev picks one of nine tags. `sites.py` has `site_status(url)`, from `data/live_profiles.json`. `companies.py`
  has `query_companies` (read-only SQL) and `fetch_live_profile`. `review_queue.py` has `propose_tag_change`, which
  only appends to `review_queue.jsonl`.
- `tagreview/config.py`: paths and the snapshot date.
- `mcp_server.py`: MCP stdio server `yc` exposing `score` and `site_status`. Jev calls are bounded at 16 at a time
  and scores are never cached.
- `demo1/`: where the presenter starts Claude Code for Demo 1. `.mcp.json` starts the server with the repo-root
  `.env`, so `TYPESAFE_API_KEY` reaches the server process and nothing else.
- `tagreview/agent.py`: Demo 2, the weekly tag review as a Pydantic AI agent. With Code Mode on, the four read tools
  are callable from the model's script and `propose_tag_change` stays a direct call. `prompts.py` holds its
  instructions and the run A and run B prompts, `cli.py` the `tagreview` command and `report.py` what a run prints and
  records.
- `measure/ground_truth.py`: the reference answers, computed in plain Python with the same tool code.
- `measure/demo2_runs.py`: the demo 2 results table, from the run records.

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

## Running demo 2

Needs `ANTHROPIC_API_KEY` (the agent) and `TYPESAFE_API_KEY` (Jev) in `.env`. Run it outside the Claude Code sandbox:
the sandbox's TLS proxy breaks the Jev client.

    uv run --env-file .env tagreview a                   # run A, the scheduled review, with Code Mode
    uv run --env-file .env tagreview a --no-code-mode    # run A with plain tool calling
    uv run --env-file .env tagreview b                   # run B, the ad hoc question
    uv run --env-file .env tagreview "<any prompt>"
    uv run python measure/demo2_runs.py                  # results table: every run A record, medians per mode

The prompts are in `tagreview/prompts.py`. Run A: "Review companies whose tag is older than 12 months. Propose a new
tag where the live profile no longer matches. Skip dead companies and list every one of them separately." Run B:
"Which companies tagged Fintech now describe themselves as AI products, and are any of them dead? Show the evidence."
"Every one of them" makes run A check every stale company's site. Without it, agents checked only the sites of the 9
companies with a changed profile.

Each run prints the scripts as the model sends them, each direct tool call, the answer, the proposals it queued, the
usage and the cost. The agent's cost comes from Pydantic AI, which prices the token usage with `genai-prices`; Jev's
cost is the sum over its calls, priced the same way. A run saves a record (usage, cost, scripts, proposals, no tool
results) to `runs/demo2/`. The agent is told the data
is a snapshot from 2026-12-01, so "older than 12 months" means tagged before 2025-12-01.

The planted data gives run A a fixed answer: 8 live companies whose live profile changed since tagging, all now AI
products, and 14 dead sites plus 1 redirected among the 267 stale tags. One more pivot, `jabu`, sits on a dead site:
run A should list it as dead, and run B should find it. The answers are in `measure/ground_truth_demo2.json`
(`uv run --env-file .env python measure/ground_truth.py stale-tags`, 89 Jev calls). The agent's instructions say a
tag needs a change only when the live profile changed since tagging and the new text classifies under another tag.
Without that rule, classifying every stale company makes Jev disagree with the stored tag about 50 times, most of it
noise such as Consumer against B2B. The agent runs on claude-sonnet-5-5 by default, for speed on stage.

## Licence

The code is under the [MIT licence](LICENSE). It does not cover the YC company data: the yc-oss mirror has no
licence, so this repo commits only company slugs, names, websites and site status (in `data/` and the
`measure/ground_truth_*.json` answers), and `data/build.py` downloads the descriptions on your machine. The data
is altered for the demos: the "pivoted" profiles and some dead or redirected sites are planted (`data/build.py`,
`data/demo1_planted.json`). They are invented and say nothing about the real companies.
