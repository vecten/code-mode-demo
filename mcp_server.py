"""MCP stdio server "yc" with the Demo 1 tools.

  uv run --env-file .env python mcp_server.py

Reads TYPESAFE_API_KEY from its own environment (demo1/.mcp.json passes the repo-root .env to this process
only). Tool calls run concurrently; Jev calls are bounded by a semaphore so a Code Mode script can fire hundreds
at once. Scores are never cached here, so every run pays for every call.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from tagreview import tools  # noqa: E402

JEV_CONCURRENCY = 16

mcp = MCPServer(
    'yc',
    instructions='Tools over a set of YC companies: score a description against a label, check a website.',
    log_level='WARNING',  # no per-request HTTP logging on stderr
)
_jev = asyncio.Semaphore(JEV_CONCURRENCY)


@mcp.tool()
async def score(text: str, label: str) -> float:
    """Score how well a company description fits a label, with a decision model.

    Returns P(yes) for "Does this company operate in or build {label}?", from 0 to 1 (3 decimals); higher is a
    better fit. `text` is the company description, `label` a short category such as "AI infrastructure".
    """
    async with _jev:
        return await tools.ascore(text, label)


@mcp.tool()
async def site_status(url: str) -> dict:
    """Check a company website. Returns {"status": "live" | "dead" | "redirected" | "unknown",
    "last_archive_date": "YYYY-MM-DD" or null}."""
    return tools.site_status(url)


if __name__ == '__main__':
    mcp.run()
