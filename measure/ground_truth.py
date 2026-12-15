"""Reference answers for the demos, computed in plain Python with the same tool code the MCP server uses.

  uv run --env-file .env python measure/ground_truth.py demo1 [--use-cache]
  uv run --env-file .env python measure/ground_truth.py stale-tags      # Demo 2, not built yet

demo1: score the first 300 descriptions of demo1/companies.csv for "AI infrastructure" (all concurrently,
bounded like the MCP server), take the 20 highest, look up their site status, keep the 10 best live ones.
Writes data/scores_cache.json (gitignored; build.py --ensure-demo1-dead reads it) and
measure/ground_truth_demo1.json (names, ids, scores, statuses: no descriptions, safe to commit).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tagreview import tools  # noqa: E402

CSV_PATH = ROOT / 'demo1' / 'companies.csv'
SCORES_CACHE = ROOT / 'data' / 'scores_cache.json'
OUT_DEMO1 = ROOT / 'measure' / 'ground_truth_demo1.json'
LABEL, N, TOP, KEEP, CONCURRENCY = 'AI infrastructure', 300, 20, 10, 16


def read_rows(path: Path = CSV_PATH, n: int = N) -> list[dict]:
    with open(path, newline='') as f:
        return list(csv.DictReader(f))[:n]


async def score_all(rows: list[dict], label: str, concurrency: int = CONCURRENCY) -> dict[str, float]:
    sem = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> tuple[str, float]:
        async with sem:
            return row['id'], await tools.ascore(row['description'], label)

    return dict(await asyncio.gather(*(one(r) for r in rows)))


def select(rows: list[dict], scores: dict[str, float], status_of: Callable[[str], dict], top: int = TOP, keep: int = KEEP) -> tuple[list[dict], list[dict]]:
    """The `top` highest scores (ties keep file order) with their site status, and the first `keep` live ones."""
    ranked = sorted(range(len(rows)), key=lambda i: (-scores[rows[i]['id']], i))[:top]
    top_rows = []
    for rank, i in enumerate(ranked, 1):
        r = rows[i]
        top_rows.append({'rank': rank, 'id': r['id'], 'name': r['name'], 'website': r['website'],
                         'score': scores[r['id']], 'site_status': status_of(r['website'])['status']})
    answer = [t for t in top_rows if t['site_status'] == 'live'][:keep]
    return top_rows, answer


def demo1(args: argparse.Namespace) -> None:
    rows = read_rows(n=args.n)
    if args.use_cache:
        cache = json.loads(SCORES_CACHE.read_text())
        assert cache['label'] == args.label, f'cache is for {cache["label"]!r}'
        scores, wall = {r['id']: cache['scores'][r['id']] for r in rows}, None
    else:
        t0 = time.perf_counter()
        scores = asyncio.run(score_all(rows, args.label, args.concurrency))
        wall = time.perf_counter() - t0
        SCORES_CACHE.write_text(json.dumps({'label': args.label, 'scores': scores}, indent=1) + '\n')
        print(f'scored {len(rows)} descriptions in {wall:.1f}s (concurrency {args.concurrency})')

    top_rows, answer = select(rows, scores, tools.site_status, args.top, args.keep)
    print(f'\nTop {args.top} of the first {len(rows)} for {args.label!r}:')
    print(f'{"#":>3}  {"score":>5}  {"status":<10}  name')
    for t in top_rows:
        print(f'{t["rank"]:>3}  {t["score"]:.3f}  {t["site_status"]:<10}  {t["name"]}')
    print(f'\nAnswer: the {args.keep} best live companies')
    for i, t in enumerate(answer, 1):
        print(f'{i:>3}  {t["score"]:.3f}  {t["site_status"]:<10}  {t["name"]}')
    plain = [t['id'] for t in top_rows[:args.keep]]
    print(f'\n{sum(t["site_status"] != "live" for t in top_rows)} of the top {args.top} are not live; '
          f'answer differs from the plain top {args.keep} in {len(set(plain) - {t["id"] for t in answer})} places')

    OUT_DEMO1.write_text(json.dumps({
        'task': f'first {len(rows)} of demo1/companies.csv scored for {args.label!r}; top {args.top}; {args.keep} best live',
        'label': args.label,
        'question': tools.question(args.label),
        'scored': len(rows),
        'wall_seconds': None if wall is None else round(wall, 2),
        'computed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'top': top_rows,
        'answer': [{'name': t['name'], 'id': t['id'], 'score': t['score'], 'site_status': t['site_status']} for t in answer],
    }, indent=1) + '\n')
    print(f'wrote {OUT_DEMO1.relative_to(ROOT)}')


def stale_tags(args: argparse.Namespace) -> None:
    raise NotImplementedError('Demo 2 (stale tags) ground truth is not built yet')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d1 = sub.add_parser('demo1', help='Demo 1 answer')
    d1.add_argument('--label', default=LABEL)
    d1.add_argument('--n', type=int, default=N)
    d1.add_argument('--top', type=int, default=TOP)
    d1.add_argument('--keep', type=int, default=KEEP)
    d1.add_argument('--concurrency', type=int, default=CONCURRENCY)
    d1.add_argument('--use-cache', action='store_true', help='reuse data/scores_cache.json instead of calling Jev')
    d1.set_defaults(func=demo1)
    sub.add_parser('stale-tags', help='Demo 2 answer (not built yet)').set_defaults(func=stale_tags)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
