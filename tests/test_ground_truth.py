import asyncio

import ground_truth


def rows(n):
    return [{'id': f'c{i}', 'name': f'C{i}', 'website': f'https://c{i}.com', 'description': f'd{i}'} for i in range(n)]


def test_select_top_and_best_live():
    rs = rows(30)
    scores = {f'c{i}': round(0.98 - i / 100, 3) for i in range(30)}
    scores['c29'] = 0.999  # jumps to rank 1
    scores['c5'] = scores['c4']  # tie keeps file order
    dead = {'https://c29.com', 'https://c2.com', 'https://c12.com'}
    top, answer = ground_truth.select(rs, scores, lambda url: {'status': 'dead' if url in dead else 'live'}, top=20, keep=10)
    assert [t['id'] for t in top[:7]] == ['c29', 'c0', 'c1', 'c2', 'c3', 'c4', 'c5']
    assert len(top) == 20 and [t['rank'] for t in top] == list(range(1, 21))
    assert [a['id'] for a in answer] == ['c0', 'c1', 'c3', 'c4', 'c5', 'c6', 'c7', 'c8', 'c9', 'c10']
    assert all(a['site_status'] == 'live' for a in answer)
    assert 'description' not in top[0]


def test_score_all_is_bounded(monkeypatch):
    in_flight = peak = 0

    async def fake_ascore(text, label):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return float(text[1:]) / 100

    monkeypatch.setattr(ground_truth.tools, 'ascore', fake_ascore)
    scores = asyncio.run(ground_truth.score_all(rows(50), 'AI infrastructure', concurrency=7))
    assert scores['c42'] == 0.42 and len(scores) == 50
    assert peak == 7


def test_stale_review_skips_dead_and_proposes_changed_labels():
    companies = [
        {'id': 'a', 'name': 'A', 'website': 'a', 'description': 'old', 'tag': 'Fintech', 'tagged_at': '2023-01-01'},  # drifted, live
        {'id': 'b', 'name': 'B', 'website': 'b', 'description': 'old', 'tag': 'Fintech', 'tagged_at': '2023-01-01'},  # drifted, dead
        {'id': 'c', 'name': 'C', 'website': 'c', 'description': 'same', 'tag': 'B2B', 'tagged_at': '2023-01-01'},  # unchanged
        {'id': 'd', 'name': 'D', 'website': 'd', 'description': 'old', 'tag': 'B2B', 'tagged_at': '2026-06-01'},  # fresh tag
        {'id': 'e', 'name': 'E', 'website': 'e', 'description': 'old', 'tag': 'B2B', 'tagged_at': '2024-01-01'},  # acquired
    ]
    live = {'a': 'new', 'b': 'new', 'c': 'same', 'd': 'new', 'e': 'new'}
    status = {'a': 'live', 'b': 'dead', 'c': 'live', 'd': 'live', 'e': 'redirected'}
    profile_of = lambda cid: {'current_description': live[cid]}  # noqa: E731
    status_of = lambda url: {'status': status[url]}  # noqa: E731
    cutoff = ground_truth.stale_cutoff()
    assert cutoff == '2025-12-01'
    changed = ground_truth.changed_live(companies, profile_of, status_of, cutoff)
    assert changed == {'a': 'new'}
    out = ground_truth.review(companies, profile_of, status_of, {'a': {'label': 'Artificial Intelligence', 'confidence': 0.9}}, cutoff)
    assert [p['id'] for p in out['proposals']] == ['a']
    assert [d['id'] for d in out['dead']] == ['b'] and [d['id'] for d in out['redirected']] == ['e']
    assert out['stale'] == 4


def test_demo2_check_compares_proposals_and_dead_names():
    import demo2_runs

    truth = {'run_a': {'proposals': [{'id': 'a'}, {'id': 'b'}], 'dead': [{'id': 'jabu', 'name': 'JABU'}, {'id': 'toko', 'name': 'Toko'}]}}
    run = {'proposals': [{'company_id': 'a'}, {'company_id': 'b'}], 'output': 'Dead: JABU (gojabu.com).'}
    assert demo2_runs.check(run, truth) == {'proposals_match': True, 'extra': [], 'missing': [], 'dead_named': 1, 'dead_total': 2}
    run['proposals'].append({'company_id': 'c'})
    assert demo2_runs.check(run, truth)['extra'] == ['c']
