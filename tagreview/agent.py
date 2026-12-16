"""Demo 2: the weekly tag review as a Pydantic AI agent, with Code Mode on or off.

With Code Mode on, the four read tools are callable from inside the model's `run_code` script; propose_tag_change
is left out of the CodeMode tool list, so every write is a call the model makes in the open. With Code Mode off the
agent is the same, minus the capability.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ParamSpec, TypedDict, TypeVar

from pydantic_ai import Agent, ModelRetry, RunContext

from tagreview import config, tools
from tagreview.prompts import INSTRUCTIONS

DEFAULT_MODEL = 'anthropic:claude-sonnet-5-5'
READ_TOOLS = ['query_companies', 'fetch_live_profile', 'site_status', 'classify_domain']
WRITE_TOOL = 'propose_tag_change'
JEV_CONCURRENCY = 16
MAX_NESTED_CALLS = 1000  # a full join (profile + site for ~270 stale companies) is ~540 calls
# A suspension is any host interaction (a tool call, a future resolving); Monty's default of 1,000 is too few.
MAX_SUSPENSIONS = 20_000


@dataclass
class Deps:
    run_id: str
    queue_path: Path = field(default_factory=lambda: config.QUEUE_PATH)


class LiveProfile(TypedDict):
    company_id: str
    website: str
    current_description: str


class SiteStatus(TypedDict):
    status: str
    last_archive_date: str | None


class Classification(TypedDict):
    label: str
    confidence: float


P = ParamSpec('P')
R = TypeVar('R')


def retry_on_value_error(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """A ValueError from the tool code (bad SQL, unknown id, unknown tag) goes back to the model as a retry."""

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return await fn(*args, **kwargs)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc

    return wrapper


_jev_slots: asyncio.Semaphore | None = None


def _jev_slot() -> asyncio.Semaphore:
    global _jev_slots
    if _jev_slots is None:
        _jev_slots = asyncio.Semaphore(JEV_CONCURRENCY)
    return _jev_slots


# --- the tools as the model sees them: names, signatures and docstrings are its documentation --------------------


@retry_on_value_error
async def query_companies(sql: str) -> list[dict[str, Any]]:
    """Run one read-only SQLite query over the company table and return the rows.

    Table `companies`:
      id TEXT PRIMARY KEY      company id, e.g. 'stripe'
      name TEXT
      website TEXT             URL
      description TEXT         the company's description as it stood when it was tagged
      tag TEXT                 current industry tag
      tagged_at TEXT           date the tag was set, 'YYYY-MM-DD'

    At most 1000 rows; aggregate or filter in SQL for more.
    """
    return tools.query_companies(sql)


@retry_on_value_error
async def fetch_live_profile(company_id: str) -> LiveProfile:
    """What the company says about itself today, from its live profile: website and current description."""
    return tools.fetch_live_profile(company_id)  # type: ignore[return-value]


async def site_status(url: str) -> SiteStatus:
    """Check a company website: status is 'live', 'dead', 'redirected' or 'unknown', with the last archive date."""
    return tools.site_status(url)  # type: ignore[return-value]


async def classify_domain(text: str) -> Classification:
    """Classify a company description into one of the tags with a decision model.

    Returns the label (one of the tags) and the model's confidence in it, from 0 to 1.
    """
    async with _jev_slot():
        return await tools.classify_domain(text)  # type: ignore[return-value]


@retry_on_value_error
async def propose_tag_change(ctx: RunContext[Deps], company_id: str, new_tag: str, evidence: str) -> dict[str, Any]:
    """Propose a new tag for a company. Queues it for a person to approve; nothing changes until they do.

    new_tag must be one of the tags. evidence: one or two sentences on why, citing the current description.
    """
    return tools.propose_tag_change(company_id, new_tag, evidence, run_id=ctx.deps.run_id, queue_path=ctx.deps.queue_path)


def build_agent(model: Any = DEFAULT_MODEL, code_mode: bool = True) -> Agent[Deps, str]:
    capabilities = []
    if code_mode:
        from pydantic_ai_harness import CodeMode

        capabilities.append(CodeMode(
            tools=READ_TOOLS,  # WRITE_TOOL is not listed, so it stays a direct call
            max_tool_calls=MAX_NESTED_CALLS,
            resource_limits={'max_suspensions': MAX_SUSPENSIONS},
        ))
    # Both modes get prompt caching, as Claude Code would.
    model_settings = {'anthropic_cache': True} if isinstance(model, str) and model.startswith('anthropic:') else None
    return Agent(
        model,
        deps_type=Deps,
        instructions=INSTRUCTIONS,
        tools=[query_companies, fetch_live_profile, site_status, classify_domain, propose_tag_change],
        capabilities=capabilities,
        model_settings=model_settings,
        name='tagreview',
    )
