"""Reference answers for the demos, computed in plain Python with the same tool code the MCP server uses.

  uv run --env-file .env python measure/ground_truth.py demo1 [--use-cache]
  uv run --env-file .env python measure/ground_truth.py stale-tags

demo1: score the first 300 descriptions of demo1/companies.csv for "AI infrastructure" (all concurrently,
bounded like the MCP server), take the 20 highest, look up their site status, keep the 10 best live ones.
Writes data/scores_cache.json (gitignored; build.py --ensure-demo1-dead reads it) and
measure/ground_truth_demo1.json (names, ids, scores, statuses: no descriptions, safe to commit).

stale-tags: the demo 2 answers. Run A ("review tags older than 12 months"): companies tagged before 12 months ahead
of the snapshot date; dead and redirected sites go in their own lists; for the live ones whose live profile differs
from the description stored at tagging, classify the live profile and propose the label where it differs from the
tag. Run B ("tagged Fintech, now AI, any dead?"): classify the live profile of every Fintech company and keep the
ones labelled Artificial Intelligence, with their site status. Writes measure/ground_truth_demo2.json (no descriptions).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
import sqlite3
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tagreview import tools  # noqa: E402
from tagreview.config import DB_PATH, SNAPSHOT_DATE  # noqa: E402

CSV_PATH = ROOT / 'demo1' / 'companies.csv'
SCORES_CACHE = ROOT / 'data' / 'scores_cache.json'
OUT_DEMO1 = ROOT / 'measure' / 'ground_truth_demo1.json'
OUT_DEMO2 = ROOT / 'measure' / 'ground_truth_demo2.json'
AI_LABEL = 'Artificial Intelligence'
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


def stale_cutoff(today: date = SNAPSHOT_DATE) -> str:
    """Tags set before this date are older than 12 months."""
    return today.replace(year=today.year - 1).isoformat()


def read_companies(db_path: Path = DB_PATH) -> list[dict]:
    with sqlite3.connect(f'file:{db_path}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute('SELECT * FROM companies ORDER BY id')]
    db.close()
    return rows


async def classify_all(texts: dict[str, str], concurrency: int = CONCURRENCY) -> dict[str, dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(cid: str, text: str) -> tuple[str, dict]:
        async with sem:
            return cid, await tools.classify_domain(text)

    return dict(await asyncio.gather(*(one(c, t) for c, t in texts.items())))


def review(companies: list[dict], profile_of: Callable[[str], dict], status_of: Callable[[str], dict],
           labels: dict[str, dict], cutoff: str) -> dict:
    """Run A's answer, given the labels of the changed live profiles."""
    stale = [c for c in companies if c['tagged_at'] < cutoff]
    out: dict[str, list] = {'proposals': [], 'dead': [], 'redirected': [], 'unchanged_label': []}
    for c in stale:
        status = status_of(c['website'])['status']
        if status in ('dead', 'redirected'):
            out[status].append({'id': c['id'], 'name': c['name'], 'tag': c['tag']})
            continue
        if c['id'] not in labels:
            continue
        label = labels[c['id']]
        entry = {'id': c['id'], 'name': c['name'], 'tag': c['tag'], 'label': label['label'], 'confidence': label['confidence']}
        out['proposals' if label['label'] != c['tag'] else 'unchanged_label'].append(entry)
    out['stale'] = len(stale)
    return out


def changed_live(companies: list[dict], profile_of: Callable[[str], dict], status_of: Callable[[str], dict], cutoff: str) -> dict[str, str]:
    """id -> live description, for stale, live companies whose live profile differs from the stored description."""
    texts = {}
    for c in companies:
        if c['tagged_at'] < cutoff and status_of(c['website'])['status'] == 'live':
            live = profile_of(c['id'])['current_description']
            if live != c['description']:
                texts[c['id']] = live
    return texts


def stale_tags(args: argparse.Namespace) -> None:
    companies = read_companies()
    cutoff = stale_cutoff()
    t0 = time.perf_counter()

    changed = changed_live(companies, tools.fetch_live_profile, tools.site_status, cutoff)
    labels = asyncio.run(classify_all(changed, args.concurrency))
    run_a = review(companies, tools.fetch_live_profile, tools.site_status, labels, cutoff)

    fintech = [c for c in companies if c['tag'] == 'Fintech']
    fin_labels = asyncio.run(classify_all({c['id']: tools.fetch_live_profile(c['id'])['current_description'] for c in fintech}, args.concurrency))
    run_b = [{'id': c['id'], 'name': c['name'], 'tagged_at': c['tagged_at'], 'confidence': fin_labels[c['id']]['confidence'],
              'site_status': tools.site_status(c['website'])['status'],
              'profile_changed': tools.fetch_live_profile(c['id'])['current_description'] != c['description']}
             for c in fintech if fin_labels[c['id']]['label'] == AI_LABEL]
    wall = time.perf_counter() - t0

    print(f'Run A: {run_a["stale"]} tags older than 12 months (before {cutoff}); {len(changed)} live profiles changed since tagging')
    print(f'  proposals ({len(run_a["proposals"])}):')
    for p in run_a['proposals']:
        print(f'    {p["id"]:<24} {p["tag"]} -> {p["label"]} ({p["confidence"]:.2f})')
    if run_a['unchanged_label']:
        print(f'  changed but same label: {[p["id"] for p in run_a["unchanged_label"]]}')
    print(f'  dead ({len(run_a["dead"])}): {", ".join(d["id"] for d in run_a["dead"])}')
    print(f'  redirected ({len(run_a["redirected"])}): {", ".join(d["id"] for d in run_a["redirected"])}')
    print(f'Run B: {len(fintech)} Fintech companies; {len(run_b)} now classify as {AI_LABEL}:')
    for b in run_b:
        print(f'    {b["id"]:<24} {b["site_status"]:<10} conf {b["confidence"]:.2f}  profile changed: {b["profile_changed"]}')
    print(f'{len(changed) + len(fintech)} Jev calls in {wall:.1f}s')

    OUT_DEMO2.write_text(json.dumps({
        'snapshot_date': SNAPSHOT_DATE.isoformat(), 'stale_before': cutoff,
        'computed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'run_a': run_a, 'run_b': {'fintech': len(fintech), 'now_ai': run_b},
    }, indent=1) + '\n')
    print(f'wrote {OUT_DEMO2.relative_to(ROOT)}')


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
    d2 = sub.add_parser('stale-tags', help='Demo 2 answers (runs A and B)')
    d2.add_argument('--concurrency', type=int, default=CONCURRENCY)
    d2.set_defaults(func=stale_tags)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
