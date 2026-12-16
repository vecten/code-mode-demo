"""Summarise demo 2 run records (runs/demo2/*.json) against measure/ground_truth_demo2.json.

  uv run python measure/demo2_runs.py [--prompt a] [--since 20261216T1600]

Per run: wall time, model requests, tool calls (direct + inside scripts), tokens, cost, whether the queued
proposals are exactly the reference set, and how many of the reference dead companies the answer names. Then the
median per mode, the figures the results table takes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tagreview.config import RUNS_DIR  # noqa: E402
from tagreview.prompts import PROMPTS  # noqa: E402
from tagreview.report import usd  # noqa: E402

GROUND_TRUTH = ROOT / 'measure' / 'ground_truth_demo2.json'
MODES = {'code_mode': 'Code mode', 'tool_calling': 'Tool calling'}


def load_runs(runs_dir: Path = RUNS_DIR, prompt: str | None = None, since: str = '') -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob('*.json'))]
    return [r for r in runs if r['run_id'] >= since and (prompt is None or r['prompt'] == prompt)]


def check(run: dict, truth: dict) -> dict:
    """Proposals: exact set match. Dead: reference dead companies named (id or name) in the final answer."""
    want = {p['id'] for p in truth['run_a']['proposals']}
    got = {p['company_id'] for p in run['proposals']}
    answer = run['output'].lower()
    dead = truth['run_a']['dead']
    named = sum(d['id'].lower() in answer or d['name'].lower() in answer for d in dead)
    return {'proposals_match': got == want, 'extra': sorted(got - want), 'missing': sorted(want - got),
            'dead_named': named, 'dead_total': len(dead)}


def row(run: dict, truth: dict) -> dict:
    c = check(run, truth)
    calls = run['tool_calls']
    nested = f' + {calls["nested_total"]}' if run['mode'] == 'code_mode' else ''
    parts = [run.get('agent_cost_usd'), run.get('jev_cost_usd')]
    cost = None if None in parts else sum(parts)  # unknown stays unknown
    return {'run': run['run_id'], 'mode': MODES[run['mode']], 'wall_s': run['wall_s'], 'requests': run['requests'],
            'calls': f'{calls["direct_total"]}{nested}', 'input': run['input_tokens'], 'output': run['output_tokens'],
            'cost': cost, 'match': 'yes' if c['proposals_match'] else f'no (+{c["extra"]} -{c["missing"]})',
            'dead': f'{c["dead_named"]}/{c["dead_total"]}'}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prompt', default='a', help='"a", "b" or the exact prompt text (default: a)')
    ap.add_argument('--since', default='', help='only runs whose id sorts at or after this, e.g. 20261216T1600')
    args = ap.parse_args(argv)
    truth = json.loads(GROUND_TRUTH.read_text())
    runs = load_runs(prompt=PROMPTS.get(args.prompt, args.prompt), since=args.since)
    if not runs:
        raise SystemExit('no matching runs in runs/demo2/')

    rows = [row(r, truth) for r in runs]
    print(f'{"run":<20} {"mode":<13} {"wall":>7} {"req":>4} {"tool calls":>11} {"input":>9} {"output":>7} {"cost":>7}  match  dead')
    for r in rows:
        print(f'{r["run"]:<20} {r["mode"]:<13} {r["wall_s"]:>6.1f}s {r["requests"]:>4} {r["calls"]:>11} {r["input"]:>9,} '
              f'{r["output"]:>7,} {usd(r["cost"]):>7}  {r["match"]}  {r["dead"]}')
    print('\nMedians:')
    for mode in MODES.values():
        rs = [r for r in rows if r['mode'] == mode]
        if rs:
            med = lambda k: statistics.median(r[k] for r in rs)  # noqa: E731
            costs = [r['cost'] for r in rs if r['cost'] is not None]
            cost = usd(statistics.median(costs) if costs else None)
            matched = sum(r['match'] == 'yes' for r in rs)
            print(f'  {mode:<13} {len(rs)} runs · wall {med("wall_s"):.1f}s · requests {med("requests"):g} · '
                  f'input {med("input"):,.0f} · output {med("output"):,.0f} · cost {cost} · proposals match {matched}/{len(rs)}')


if __name__ == '__main__':
    main()
