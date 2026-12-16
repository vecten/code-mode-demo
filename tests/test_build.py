"""build.py on a small synthetic fixture: no network, no downloaded snapshots."""

from datetime import datetime, timezone

import pytest

import build

INDUSTRIES = ['B2B', 'Fintech', 'Consumer', 'Healthcare', 'Real Estate and Construction']


def fixture(n=60):
    """(slugs, profiles snapshot, sites snapshot), shaped like the yc-oss mirror rows build.py reads."""
    slugs, profiles, sites = [], {}, {}
    for i in range(n):
        cid = f'co-{i:02d}'
        slugs.append(cid)
        profiles[cid] = {'slug': cid, 'name': f'Company {i}', 'one_liner': f'One liner {i}.', 'long_description': f'Long\r\ndescription {i}, with a comma.',
                         'industry': INDUSTRIES[i % len(INDUSTRIES)], 'tags': ['AI'], 'batch': 'Summer 2019'}
        if i == 7:
            continue  # no site data -> dropped
        sites[cid] = {'slug': cid, 'website': '' if i == 8 else f'https://www.company{i}.com/',
                       'status': {3: 'Inactive', 4: 'Acquired', 6: 'Inactive'}.get(i, 'Active'),
                       'launched_at': int(datetime(2019, 6, 1, tzinfo=timezone.utc).timestamp())}
    return slugs, profiles, sites


def test_rows_drop_missing_websites_and_keep_order():
    rows = build.build_rows(*fixture())
    ids = [r['id'] for r in rows]
    assert 'co-07' not in ids and 'co-08' not in ids
    assert ids == sorted(ids)
    r = rows[0]
    assert r['description'] == 'One liner 0.\n\nLong\ndescription 0, with a comma.'
    assert r['tag'] == 'B2B'
    assert '2019-06-01' <= r['tagged_at'] <= build.REF_DATE.isoformat()


def test_statuses_follow_the_mirror():
    profiles = build.build_profiles(build.build_rows(*fixture()))
    assert profiles['co-03']['site_status'] == 'dead'
    assert profiles['co-04']['site_status'] == 'redirected'
    assert {p['site_status'] for p in profiles.values()} <= {'live', 'dead', 'redirected'}


def test_drifts_are_planted_on_matching_tags():
    rows = build.build_rows(*fixture())
    profiles = build.build_profiles(rows)
    by_id = {r['id']: r for r in rows}
    drifted = [cid for cid, p in profiles.items() if p['current_description'] != by_id[cid]['description']]
    assert len(drifted) == len(build.DRIFTS) + 1 == build.N_DRIFTS
    assert sum(by_id[c]['tag'] == 'Fintech' for c in drifted) == 6
    dead = [c for c in drifted if profiles[c]['site_status'] != 'live']
    assert len(dead) == 1 and by_id[dead[0]]['tag'] == 'Fintech' and profiles[dead[0]]['site_status'] == 'dead'


def test_build_is_deterministic(tmp_path):
    outputs = []
    for run in range(2):
        rows = build.build_rows(*fixture())
        out = tmp_path / str(run)
        build.write_csv(rows, out / 'companies.csv')
        build.write_json(build.build_profiles(rows), out / 'profiles.json')
        build.write_db(rows, out / 'companies.db')
        outputs.append(((out / 'companies.csv').read_bytes(), (out / 'profiles.json').read_bytes()))
    assert outputs[0] == outputs[1]
    lines = outputs[0][0].decode().splitlines()
    assert lines[0] == 'id,name,website,description' and len(lines) == 59  # one physical line per company


def test_db_schema(tmp_path):
    import sqlite3
    rows = build.build_rows(*fixture())
    build.write_db(rows, tmp_path / 'c.db')
    with sqlite3.connect(tmp_path / 'c.db') as db:
        cols = [c[1] for c in db.execute('PRAGMA table_info(companies)')]
        n = db.execute('SELECT count(*) FROM companies').fetchone()[0]
    assert cols == ['id', 'name', 'website', 'description', 'tag', 'tagged_at'] and n == len(rows)


@pytest.mark.parametrize('seed', range(5))
def test_demo1_plant_makes_the_top_20_interesting(seed, monkeypatch):
    monkeypatch.setattr(build, 'DEMO1_N', 50)
    rows = build.build_rows(*fixture())
    scores = {r['id']: round(build.h(r['id'], seed), 3) for r in rows}
    statuses = {r['id']: build.base_status(r) for r in rows}
    planted = build.demo1_plant(rows, statuses, scores)
    statuses.update(planted)
    first = rows[:50]
    top = [first[i]['id'] for i in sorted(range(len(first)), key=lambda i: (-scores[first[i]['id']], i))[:20]]
    assert sum(statuses[c] != 'live' for c in top) >= 3
    assert sum(statuses[c] != 'live' for c in top[:10]) >= 2
    assert set(planted) <= set(top[1:9])
    assert planted == build.demo1_plant(rows, {r['id']: build.base_status(r) for r in rows}, scores)  # deterministic
    profiles = build.build_profiles(rows, planted)
    assert all(profiles[c]['site_status'] == s for c, s in planted.items())


def test_slug_list_skips_comments(tmp_path):
    f = tmp_path / 'companies.txt'
    f.write_text('# header\nalpha\n\nbeta\n')
    assert build.load_slugs(f) == ['alpha', 'beta']


def test_committed_inputs_are_consistent():
    import json
    slugs = build.load_slugs()
    assert len(slugs) == 500 and len(set(slugs)) == 500
    planted = json.loads(build.PLANTED_PATH.read_text())
    assert set(planted) <= set(slugs) and set(planted.values()) <= {'dead', 'redirected'}


def test_fetch_pins_every_snapshot_by_commit_and_hash():
    import fetch
    assert set(fetch.SNAPSHOTS) == {'profiles', 'sites'}
    for commit, digest in fetch.SNAPSHOTS.values():
        assert len(commit) == 40 and len(digest) == 64
