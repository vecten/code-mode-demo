import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError

from tagreview import tools


@pytest.mark.parametrize(
    ('answer', 'confidence', 'expected'),
    [(True, 0.92, 0.96), (True, 0.0, 0.5), (True, 1.0, 1.0), (False, 0.98, 0.01), (False, 0.5, 0.25), (False, 0.0, 0.5)],
)
def test_p_yes_from_bool_and_threshold_distance(answer, confidence, expected):
    assert tools.p_yes(answer, confidence) == pytest.approx(expected)


def test_output_type_asks_the_yes_no_question_with_criteria():
    schema = json.dumps(tools._agent('AI infrastructure').output_json_schema())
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
        monkeypatch.setattr(tools, '_agent', lambda label: agent)
        monkeypatch.setattr(tools, '_model', lambda: None)

        async def no_sleep(_):
            pass

        monkeypatch.setattr(tools.asyncio, 'sleep', no_sleep)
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
    agent = fake(*[ModelAPIError('jev-latest', 'down')] * tools.ATTEMPTS)
    with pytest.raises(ModelAPIError):
        tools.score('x', 'y')
    assert agent.calls == tools.ATTEMPTS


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
