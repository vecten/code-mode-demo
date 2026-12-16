"""The decision model Jev (TypeSafe, via Pydantic AI): one model per event loop, retries, and a spend tally."""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

# Pydantic AI prints a first-run banner and checks for updates over the network; neither belongs in an MCP stdio
# server or in a timed run.
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

from pydantic_ai import Agent  # noqa: E402
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError  # noqa: E402
from pydantic_ai.models import Model  # noqa: E402

JEV_MODEL = 'jev-latest'
JEV_TIMEOUT_S = 10.0
ATTEMPTS = 4  # on top of the TypeSafe SDK's own two retries
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


@dataclass
class Spend:
    """Jev calls made and their cost in USD (genai-prices, via Pydantic AI); `priced` counts calls with a known cost."""

    calls: int = 0
    priced: int = 0
    cost: Decimal = Decimal(0)


spend = Spend()


def reset_spend() -> Spend:
    global spend
    spend = Spend()
    return spend


_loop_model: tuple[asyncio.AbstractEventLoop, Model] | None = None


def model() -> Model:
    """One Jev model (one HTTP connection pool) per event loop; reads TYPESAFE_API_KEY from the environment."""
    global _loop_model
    loop = asyncio.get_running_loop()
    if _loop_model is None or _loop_model[0] is not loop:
        from pydantic_ai.models.typesafe import TypeSafeModel

        _loop_model = (loop, TypeSafeModel(JEV_MODEL))
    return _loop_model[1]


def retryable(exc: BaseException) -> bool:
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in RETRYABLE_STATUS
    return isinstance(exc, (ModelAPIError, asyncio.TimeoutError, TimeoutError))


async def run(agent: Agent[None, Any], text: str) -> Any:
    """One Jev run, retried on transient errors with jittered backoff. Adds the run's cost to `spend`."""
    for attempt in range(ATTEMPTS):
        try:
            result = await agent.run(text, model=model())
            break
        except Exception as exc:
            if attempt == ATTEMPTS - 1 or not retryable(exc):
                raise
            await asyncio.sleep(0.5 * 2**attempt + random.random() * 0.25)
    spend.calls += 1
    cost = getattr(getattr(result, 'usage', None), 'cost', None)
    if isinstance(cost, Decimal):
        spend.priced += 1
        spend.cost += cost
    return result


def confidence(result: Any, field: str) -> float:
    """Jev's confidence for one output field, from the response's provider details."""
    value = (result.response.provider_details or {}).get('confidence', {}).get(field)
    if value is None:
        raise RuntimeError(f'Jev returned no confidence for {field!r}')
    return float(value)
