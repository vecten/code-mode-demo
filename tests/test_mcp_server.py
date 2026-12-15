import asyncio
import json

import mcp_server


def test_registers_exactly_the_two_tools():
    names = sorted(t.name for t in asyncio.run(mcp_server.mcp.list_tools()))
    assert names == ['score', 'site_status']


def test_tool_schemas():
    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert set(tools['score'].input_schema['required']) == {'text', 'label'}
    assert tools['site_status'].input_schema['required'] == ['url']


def test_score_calls_are_concurrent_but_bounded(monkeypatch):
    in_flight = peak = 0

    async def fake_ascore(text, label):
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return 0.5

    async def main():
        mcp_server._jev = asyncio.Semaphore(mcp_server.JEV_CONCURRENCY)
        return await asyncio.gather(*(mcp_server.mcp.call_tool('score', {'text': f't{i}', 'label': 'AI'}) for i in range(60)))

    monkeypatch.setattr(mcp_server.tools, 'ascore', fake_ascore)
    results = asyncio.run(main())
    assert len(results) == 60 and not any(r.is_error for r in results)
    assert peak == mcp_server.JEV_CONCURRENCY


def test_site_status_tool(monkeypatch):
    monkeypatch.setattr(mcp_server.tools, 'site_status', lambda url: {'status': 'live', 'last_archive_date': '2026-11-30'})
    result = asyncio.run(mcp_server.mcp.call_tool('site_status', {'url': 'https://x.com'}))
    assert json.loads(result.content[0].text) == {'status': 'live', 'last_archive_date': '2026-11-30'}
