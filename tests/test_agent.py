"""Demo 2 agent wiring, driven by a scripted FunctionModel: no network, no API keys."""

import json

import pytest
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from tagreview import agent as ag
from tagreview import cli, tools

SCRIPT = """import asyncio
rows = await query_companies(sql="select id, website from companies where tag = 'Fintech' order by id limit 3")
profiles = await asyncio.gather(*[fetch_live_profile(company_id=r['id']) for r in rows])
sites = await asyncio.gather(*[site_status(url=r['website']) for r in rows])
labels = await asyncio.gather(*[classify_domain(text=p['current_description']) for p in profiles])
[(r['id'], s['status'], l['label']) for r, s, l in zip(rows, sites, labels)]
"""


@pytest.fixture(autouse=True)
def no_jev(monkeypatch):
    async def fake_classify(text):
        return {'label': 'Artificial Intelligence' if 'AI' in text else 'Fintech', 'confidence': 0.9}

    monkeypatch.setattr(tools, 'classify_domain', fake_classify)


def scripted(*steps, seen=None):
    """A streaming FunctionModel that answers each request with the next step: a (tool, args) call or text."""
    queue = list(steps)

    async def stream(messages, info: AgentInfo):
        if seen is not None:
            seen.append(info)
        step = queue.pop(0)
        if isinstance(step, str):
            yield step
        else:
            yield {0: DeltaToolCall(step[0], json.dumps(step[1]))}

    return FunctionModel(stream_function=stream)


async def run(model, tmp_path, code_mode=True):
    out = tmp_path / 'out.txt'
    with open(out, 'w') as f:
        record = await cli.run('review', model=model, code_mode=code_mode, queue_path=tmp_path / 'q.jsonl', out=f, record_dir=tmp_path / 'runs')
    return record, out.read_text()


@pytest.mark.anyio
async def test_code_mode_runs_the_script_and_keeps_the_write_tool_direct(tmp_path):
    seen = []
    model = scripted(('run_code', {'code': SCRIPT}),
                     ('propose_tag_change', {'company_id': 'wibond', 'new_tag': 'Artificial Intelligence', 'evidence': 'pivot'}),
                     'done', seen=seen)
    record, printed = await run(model, tmp_path)

    assert {t.name for t in seen[0].function_tools} == {'run_code', 'propose_tag_change'}
    assert record['tool_calls']['direct'] == {'run_code': 1, 'propose_tag_change': 1}
    assert record['tool_calls']['nested'] == {'query_companies': 1, 'fetch_live_profile': 3, 'site_status': 3, 'classify_domain': 3}
    assert record['scripts'] == [SCRIPT]
    assert record['proposals'] == [{'company_id': 'wibond', 'current_tag': 'Fintech', 'new_tag': 'Artificial Intelligence', 'evidence': 'pivot'}]
    assert '┌ script 1' in printed and '→ propose_tag_change(' in printed and '+ 10 inside 1 script(s)' in printed
    saved = json.loads((tmp_path / 'runs' / f'{record["run_id"]}.json').read_text())
    assert saved['mode'] == 'code_mode'
    assert tools.fetch_live_profile('wibond')['current_description'][:40] not in json.dumps(saved)  # no tool results saved


@pytest.mark.anyio
async def test_a_script_cannot_call_the_write_tool(tmp_path):
    model = scripted(('run_code', {'code': "await propose_tag_change(company_id='wibond', new_tag='B2B', evidence='x')"}), 'gave up')
    record, printed = await run(model, tmp_path)
    assert record['proposals'] == []
    assert not (tmp_path / 'q.jsonl').exists()
    assert 'propose_tag_change' in printed  # the sandbox's error names it


@pytest.mark.anyio
async def test_no_code_mode_exposes_every_tool_directly(tmp_path):
    seen = []
    model = scripted(('fetch_live_profile', {'company_id': 'wibond'}), 'done', seen=seen)
    record, _ = await run(model, tmp_path, code_mode=False)
    assert {t.name for t in seen[0].function_tools} == {*ag.READ_TOOLS, ag.WRITE_TOOL}
    assert record['mode'] == 'tool_calling'
    assert record['tool_calls']['direct'] == {'fetch_live_profile': 1} and record['tool_calls']['nested_total'] == 0


@pytest.fixture
def anyio_backend():
    return 'asyncio'
