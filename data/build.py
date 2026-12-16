"""Build the demo data from the YC companies listed in data/companies.txt. Everything it writes holds company
descriptions from the unlicensed yc-oss mirror, so all of it is gitignored and generated locally.

  uv run python data/build.py [--ensure-demo1-dead]

Inputs: data/companies.txt (committed: 500 slugs) and two pinned mirror snapshots that data/fetch.py downloads
into data/raw/ on first use: descriptions, industry and batch from one, website, status and launch date from the
other.

Writes:
  data/companies.db        SQLite table companies(id, name, website, description, tag, tagged_at)
  data/live_profiles.json  {id: {website, site_status, last_archive_date, current_description}}
  demo1/companies.csv      id,name,website,description, in a fixed order

Every choice is deterministic: "random" picks hash the company id, and dates count back from REF_DATE, not
today. --ensure-demo1-dead reads data/scores_cache.json (written by measure/ground_truth.py demo1), picks
dead or redirected sites to plant among the top-scored companies, so the "10 best live" answer differs from the
top 10, and saves the pick to data/demo1_planted.json. That file is committed: a plain build applies it, so a fresh
clone gets the same planted sites without live scoring.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COMPANIES_LIST = ROOT / 'data' / 'companies.txt'
PLANTED_PATH = ROOT / 'data' / 'demo1_planted.json'
DB_PATH = ROOT / 'data' / 'companies.db'
PROFILES_PATH = ROOT / 'data' / 'live_profiles.json'
CSV_PATH = ROOT / 'demo1' / 'companies.csv'
SCORES_CACHE = ROOT / 'data' / 'scores_cache.json'

REF_DATE = date(2026, 12, 1)
DEMO1_LABEL = 'AI infrastructure'
DEMO1_N, DEMO1_TOP, DEMO1_KEEP = 300, 20, 10
BASE_DEAD_RATE = 0.04  # planted dead sites on top of the mirror's Inactive companies
N_DRIFTS = 9  # 8 on live sites, 1 on a dead site (demo 2 run B: "are any of them dead?")

SEASON_MONTH = {'Winter': 1, 'Spring': 4, 'Summer': 6, 'Fall': 9, 'Autumn': 9}


def h(*parts: object) -> float:
    """Deterministic uniform number in [0, 1) from the parts."""
    digest = hashlib.sha256('|'.join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


# --- inputs --------------------------------------------------------------------------------------------------------


def load_slugs(path: Path = COMPANIES_LIST) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip() and not line.startswith('#')]


def load_snapshot(name: str) -> dict[str, dict]:
    """slug -> company, from one of the pinned mirror snapshots (downloaded on first use)."""
    return {row['slug']: row for row in json.loads(fetch.fetch(name).read_text())}


# --- rows ----------------------------------------------------------------------------------------------------------


def clean(text: str | None) -> str:
    return (text or '').replace('\r\n', '\n').replace('\r', '\n').strip()


def launch_date(company: dict, yc: dict) -> date:
    if yc.get('launched_at'):
        return datetime.fromtimestamp(yc['launched_at'], tz=timezone.utc).date()
    season, _, year = (company.get('batch') or '').partition(' ')
    if year.isdigit():
        return date(int(year), SEASON_MONTH.get(season, 1), 1)
    return REF_DATE - timedelta(days=730)


def pick_tag(company: dict) -> str:
    return company.get('industry') or (company.get('tags') or ['Other'])[0]


def tagged_at(cid: str, launched: date) -> date:
    """Somewhere between launch and REF_DATE: old companies mostly have tags older than a year, new ones fresh."""
    launched = min(launched, REF_DATE)
    span = (REF_DATE - launched).days
    return launched + timedelta(days=int(h(cid, 'tagged_at') * span))


def build_rows(slugs: list[str], profiles: dict[str, dict], sites: dict[str, dict]) -> list[dict]:
    """Companies with a profile and a website, in the order of the slug list."""
    rows = []
    for slug in slugs:
        c, yc = profiles.get(slug), sites.get(slug)
        if not c or not yc or not (yc.get('website') or '').strip():
            continue
        launched = launch_date(c, yc)
        rows.append({
            'id': slug,
            'name': c['name'],
            'website': yc['website'].strip(),
            'description': clean(c.get('one_liner')) + '\n\n' + clean(c.get('long_description')),
            'tag': pick_tag(c),
            'tagged_at': tagged_at(slug, launched).isoformat(),
            # not written to the DB; used for the profiles
            '_status': yc.get('status') or 'Active',
            '_launched': launched,
        })
    return rows


# --- live profiles -------------------------------------------------------------------------------------------------

DRIFTS = [
    # (tag the company must carry, what it says about itself now); all on live sites
    ('Fintech', '{name} has pivoted from payments to AI: it now sells an LLM agent that reads invoices, contracts and email threads and posts the results straight into the customer\'s ERP. The original card product was wound down.'),
    ('Fintech', '{name} now builds GPU inference infrastructure: a serverless platform that lets teams deploy open-weight language models behind an API, with autoscaling and per-token billing. Lending is no longer offered.'),
    ('Fintech', '{name} is now an AI copilot for customer support teams: it drafts replies, summarises tickets and resolves routine requests on its own across chat and email. The banking app it launched with has been retired.'),
    ('Fintech', '{name} makes an AI coding assistant for enterprise engineering teams that reviews pull requests, writes tests and explains legacy code. It no longer offers financial services.'),
    ('Fintech', '{name} now sells a vector database and retrieval API for building RAG applications on top of large language models. The insurance product it started with has been sunset.'),
    ('Consumer', '{name} has become an AI agent platform for e-commerce operators: autonomous agents that write listings, answer shoppers and reprice inventory. The consumer app is no longer available.'),
    ('Healthcare', '{name} now builds an LLM evaluation and observability platform that traces, scores and monitors model outputs in production for any industry. It has left healthcare.'),
    ('Real Estate and Construction', '{name} now offers synthetic training data and labelling for machine-learning teams, generated by its own AI models. The property software it started with is discontinued.'),
]
# A pivot whose site has since died: run A must list it as dead, not propose a tag; run B should find it.
DEAD_DRIFT = ('Fintech', '{name} relaunched as an AI meeting assistant: a large language model joins sales calls, writes the notes and updates the CRM on its own. Its consumer wallet and all financial services have been shut down.')


def archive_date(cid: str, status: str) -> str:
    if status == 'live':
        days = int(h(cid, 'archive') * 21)
    elif status == 'redirected':
        days = 30 + int(h(cid, 'archive') * 300)
    else:
        days = 90 + int(h(cid, 'archive') * 600)
    return (REF_DATE - timedelta(days=days)).isoformat()


def base_status(row: dict) -> str:
    if row['_status'] == 'Inactive':
        return 'dead'
    if row['_status'] == 'Acquired':
        return 'redirected'
    return 'dead' if h(row['id'], 'dead') < BASE_DEAD_RATE else 'live'


def pick_drifts(rows: list[dict], statuses: dict[str, str]) -> dict[str, str]:
    """id -> drift template, for companies with the template's tag whose tag is over two years old: live sites for
    DRIFTS, a dead site for DEAD_DRIFT."""
    cutoff = (REF_DATE - timedelta(days=730)).isoformat()
    taken: dict[str, str] = {}
    wanted = [(tag, template, 'live') for tag, template in DRIFTS] + [(*DEAD_DRIFT, 'dead')]
    for i, (tag, template, status) in enumerate(wanted):
        pool = [r for r in rows if r['tag'] == tag and statuses[r['id']] == status and r['tagged_at'] < cutoff and r['id'] not in taken]
        pool.sort(key=lambda r: h(r['id'], 'drift', i))
        if pool:
            taken[pool[0]['id']] = template
    return taken


def build_profiles(rows: list[dict], planted: dict[str, str] | None = None) -> dict[str, dict]:
    """planted: id -> forced site_status (the Demo 1 dead sites)."""
    statuses = {r['id']: base_status(r) for r in rows}
    drifts = pick_drifts(rows, statuses)  # from the base statuses, so planting never moves a drift
    statuses.update(planted or {})
    profiles = {}
    for r in rows:
        status = statuses[r['id']]
        drift = drifts.get(r['id'])
        profiles[r['id']] = {
            'website': r['website'],
            'site_status': status,
            'last_archive_date': archive_date(r['id'], status),
            'current_description': drift.format(name=r['name']) if drift else r['description'],
        }
    return profiles


def demo1_plant(rows: list[dict], statuses: dict[str, str], scores: dict[str, float]) -> dict[str, str]:
    """Dead/redirected sites to plant so that, among the top 20 of the first 300, at least 3 are not live and at
    least 2 of those sit in the top 10. Candidates are live companies at ranks 2-9 (not the boundaries, so small
    score drift between runs keeps them inside the top 10), in a hash order."""
    first = [r for r in rows[:DEMO1_N] if r['id'] in scores]
    ranked = sorted(range(len(first)), key=lambda i: (-scores[first[i]['id']], i))
    top = [first[i]['id'] for i in ranked[:DEMO1_TOP]]
    planted: dict[str, str] = {}

    def non_live(ids: list[str]) -> int:
        return sum((planted.get(i) or statuses[i]) != 'live' for i in ids)

    candidates = sorted((i for i in top[1:9] if statuses[i] == 'live'), key=lambda i: h(i, 'demo1-dead'))
    kinds = ['dead', 'redirected', 'dead', 'dead']
    for cid in candidates:
        if non_live(top) >= 3 and non_live(top[:DEMO1_KEEP]) >= 2:
            break
        planted[cid] = kinds[len(planted) % len(kinds)]
    return planted


def load_scores(path: Path = SCORES_CACHE, label: str = DEMO1_LABEL) -> dict[str, float]:
    if not path.exists():
        raise SystemExit(f'{path} not found: run `uv run python measure/ground_truth.py demo1` first')
    cache = json.loads(path.read_text())
    if cache.get('label') != label:
        raise SystemExit(f'{path} holds scores for {cache.get("label")!r}, not {label!r}')
    return cache['scores']


# --- outputs -------------------------------------------------------------------------------------------------------


def write_db(rows: list[dict], path: Path = DB_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with sqlite3.connect(path) as db:
        db.execute('CREATE TABLE companies (id TEXT PRIMARY KEY, name TEXT NOT NULL, website TEXT NOT NULL, '
                   'description TEXT NOT NULL, tag TEXT NOT NULL, tagged_at TEXT NOT NULL)')
        db.executemany('INSERT INTO companies VALUES (?, ?, ?, ?, ?, ?)',
                       [(r['id'], r['name'], r['website'], r['description'], r['tag'], r['tagged_at']) for r in rows])
    db.close()


def write_csv(rows: list[dict], path: Path = CSV_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['id', 'name', 'website', 'description'])
        # One physical line per company: a hand-rolled CSV parser in a Code Mode script should not trip on
        # multi-line quoted fields. The DB keeps the paragraphs.
        w.writerows([r['id'], r['name'], r['website'], ' '.join(r['description'].split())] for r in rows)


def write_json(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ensure-demo1-dead', action='store_true',
                    help='pick the Demo 1 planted sites again from data/scores_cache.json and save them to data/demo1_planted.json')
    args = ap.parse_args(argv)

    rows = build_rows(load_slugs(), load_snapshot('profiles'), load_snapshot('sites'))
    planted: dict[str, str] = {}
    if args.ensure_demo1_dead:
        statuses = {r['id']: base_status(r) for r in rows}
        planted = demo1_plant(rows, statuses, load_scores())
        write_json(planted, PLANTED_PATH)
    elif PLANTED_PATH.exists():
        planted = json.loads(PLANTED_PATH.read_text())
    profiles = build_profiles(rows, planted)

    write_db(rows)
    write_csv(rows)
    write_json(profiles, PROFILES_PATH)

    from collections import Counter
    status = Counter(p['site_status'] for p in profiles.values())
    old = sum(r['tagged_at'] < (REF_DATE - timedelta(days=365)).isoformat() for r in rows)
    drifted = [cid for cid, p in profiles.items() if p['current_description'] != next(r for r in rows if r['id'] == cid)['description']]
    print(f'{len(rows)} companies -> {DB_PATH.relative_to(ROOT)}, {CSV_PATH.relative_to(ROOT)}, {PROFILES_PATH.relative_to(ROOT)}')
    print(f'site status: {dict(status)}; tags older than 12 months: {old}/{len(rows)}; drifted descriptions: {len(drifted)}')
    if planted:
        print(f'demo1 planted: {planted}')


if __name__ == '__main__':
    main()
