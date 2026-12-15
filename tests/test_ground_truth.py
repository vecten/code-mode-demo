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
