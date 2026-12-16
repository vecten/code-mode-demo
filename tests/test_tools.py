import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

from tagreview import tools
from tagreview.tools import classify, jev
from tagreview.tools import scoring as score_mod


@pytest.mark.parametrize(
    ('answer', 'confidence', 'expected'),
    [(True, 0.92, 0.96), (True, 0.0, 0.5), (True, 1.0, 1.0), (False, 0.98, 0.01), (False, 0.5, 0.25), (False, 0.0, 0.5)],
)
def test_p_yes_from_bool_and_threshold_distance(answer, confidence, expected):
    assert tools.p_yes(answer, confidence) == pytest.approx(expected)


def test_output_type_asks_the_yes_no_question_with_criteria():
    schema = json.dumps(score_mod._agent('AI infrastructure').output_json_schema())
    assert 'Does this company operate in or build AI infrastructure?' in schema
    assert 'The company operates in or builds AI infrastructure.' in schema


class FakeAgent:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    async def run(self, text, model=None):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        fits, confidence = outcome
        return SimpleNamespace(output=SimpleNamespace(fits=fits), response=SimpleNamespace(provider_details={'confidence': {'fits': confidence}}))


@pytest.fixture
def fake(monkeypatch):
    def install(*outcomes):
        agent = FakeAgent(outcomes)
        monkeypatch.setattr(score_mod, '_agent', lambda label: agent)
        monkeypatch.setattr(jev, 'model', lambda: None)

        async def no_sleep(_):
            pass

        monkeypatch.setattr(jev.asyncio, 'sleep', no_sleep)
        return agent

    return install


def test_score_returns_p_yes_rounded(fake):
    fake((False, 0.9123))
    assert tools.score('a bakery', 'AI infrastructure') == 0.044


def test_score_retries_transient_errors(fake):
    agent = fake(ModelAPIError('jev-latest', 'connection reset'), ModelHTTPError(503, 'jev-latest'), (True, 0.92))
    assert asyncio.run(tools.ascore('x', 'y')) == 0.96
    assert agent.calls == 3


def test_score_does_not_retry_client_errors(fake):
    agent = fake(ModelHTTPError(400, 'jev-latest'), (True, 0.92))
    with pytest.raises(ModelHTTPError):
        tools.score('x', 'y')
    assert agent.calls == 1


def test_score_gives_up_after_attempts(fake):
    agent = fake(*[ModelAPIError('jev-latest', 'down')] * jev.ATTEMPTS)
    with pytest.raises(ModelAPIError):
        tools.score('x', 'y')
    assert agent.calls == jev.ATTEMPTS


@pytest.mark.parametrize(
    ('url', 'normalised'),
    [
        ('https://www.Example.com/', 'example.com'),
        ('http://example.com', 'example.com'),
        ('example.com', 'example.com'),
        ('https://rethoric.com/ycombinator?ref=yc#top', 'rethoric.com/ycombinator'),
        ('  HTTPS://WWW.A.IO/Path/ ', 'a.io/path'),
    ],
)
def test_normalise_url(url, normalised):
    assert tools.normalise_url(url) == normalised


@pytest.fixture
def profiles(tmp_path):
    path = tmp_path / 'live_profiles.json'
    path.write_text(json.dumps({
        'a': {'website': 'https://www.alpha.com/', 'site_status': 'live', 'last_archive_date': '2026-11-20', 'current_description': 'x'},
        'b': {'website': 'http://beta.io/home', 'site_status': 'dead', 'last_archive_date': '2025-03-01', 'current_description': 'x'},
        'c': {'website': 'https://shared.dev/one', 'site_status': 'live', 'last_archive_date': '2026-11-01', 'current_description': 'x'},
        'd': {'website': 'https://shared.dev/two', 'site_status': 'redirected', 'last_archive_date': '2026-05-01', 'current_description': 'x'},
    }))
    return path


def test_site_status_matches_normalised_url(profiles):
    assert tools.site_status('alpha.com', profiles) == {'status': 'live', 'last_archive_date': '2026-11-20'}
    assert tools.site_status('HTTPS://ALPHA.COM', profiles)['status'] == 'live'
    assert tools.site_status('https://www.beta.io/home/', profiles)['status'] == 'dead'
    assert tools.site_status('https://shared.dev/two', profiles)['status'] == 'redirected'


def test_site_status_falls_back_to_a_unique_host(profiles):
    assert tools.site_status('https://beta.io', profiles)['status'] == 'dead'
    assert tools.site_status('https://shared.dev', profiles)['status'] == 'unknown'  # two profiles share the host


def test_site_status_unknown(profiles, tmp_path):
    assert tools.site_status('https://nowhere.example', profiles) == {'status': 'unknown', 'last_archive_date': None}
    assert tools.site_status('https://alpha.com', tmp_path / 'missing.json')['status'] == 'unknown'


# --- demo 2 -----------------------------------------------------------------------------------------------------------

import sqlite3  # noqa: E402


@pytest.fixture
def db(tmp_path):
    path = tmp_path / 'c.db'
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE companies (id TEXT PRIMARY KEY, name TEXT, website TEXT, description TEXT, tag TEXT, tagged_at TEXT)')
        conn.execute("INSERT INTO companies VALUES ('acme', 'Acme', 'https://acme.com', 'Payments.', 'Fintech', '2023-01-01')")
    conn.close()
    return path


def test_query_companies_reads_rows_as_dicts(db):
    assert tools.query_companies('select id, tag from companies', db) == [{'id': 'acme', 'tag': 'Fintech'}]


@pytest.mark.parametrize('sql', ["delete from companies", "update companies set tag = 'B2B'", "select 1; drop table companies"])
def test_query_companies_refuses_writes(db, sql):
    with pytest.raises((ValueError, sqlite3.Error)):
        tools.query_companies(sql, db)
    assert tools.query_companies('select tag from companies', db) == [{'tag': 'Fintech'}]


def test_fetch_live_profile(tmp_path):
    path = tmp_path / 'p.json'
    path.write_text(json.dumps({'acme': {'website': 'https://acme.com', 'site_status': 'dead', 'last_archive_date': '2025-01-01', 'current_description': 'Now AI.'}}))
    assert tools.fetch_live_profile('acme', path) == {'company_id': 'acme', 'website': 'https://acme.com', 'current_description': 'Now AI.'}
    with pytest.raises(ValueError):
        tools.fetch_live_profile('nope', path)


def test_propose_tag_change_appends_and_validates(db, tmp_path):
    queue = tmp_path / 'q.jsonl'
    out = tools.propose_tag_change('acme', 'Artificial Intelligence', 'Now sells an AI agent.', run_id='r1', queue_path=queue, db_path=db)
    assert out['queued'] is True
    row = json.loads(queue.read_text())
    assert (row['company_id'], row['current_tag'], row['new_tag'], row['run_id']) == ('acme', 'Fintech', 'Artificial Intelligence', 'r1')
    with pytest.raises(ValueError, match='not a tag'):
        tools.propose_tag_change('acme', 'Robots', 'x', queue_path=queue, db_path=db)
    with pytest.raises(ValueError, match='No company'):
        tools.propose_tag_change("o'brien", 'B2B', 'x', queue_path=queue, db_path=db)
    assert len(queue.read_text().splitlines()) == 1


def test_classify_domain_returns_label_and_confidence(monkeypatch):
    class Fake:
        async def run(self, text, model=None):
            return SimpleNamespace(output=SimpleNamespace(domain='Fintech'), response=SimpleNamespace(provider_details={'confidence': {'domain': 0.8766}}))

    monkeypatch.setattr(classify, '_agent', lambda: Fake())
    monkeypatch.setattr(jev, 'model', lambda: None)
    assert asyncio.run(tools.classify_domain('a bank')) == {'label': 'Fintech', 'confidence': 0.877}


def test_domain_question_lists_every_tag():
    schema = json.dumps(classify._agent().output_json_schema())
    assert all(tag in schema for tag in tools.DOMAINS)


def test_jev_spend_counts_calls_and_cost(fake):
    from decimal import Decimal

    agent = fake((True, 0.5))
    original = agent.run

    async def run_with_cost(text, model=None):
        result = await original(text, model)
        result.usage = SimpleNamespace(cost=Decimal('0.0001'))
        return result

    agent.run = run_with_cost
    spend = jev.reset_spend()
    tools.score('x', 'y')
    assert (jev.spend.calls, jev.spend.priced, jev.spend.cost) == (1, 1, Decimal('0.0001'))
    assert spend is jev.spend
