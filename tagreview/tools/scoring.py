"""score(text, label): P(yes) that a company operates in or builds `label` (demo 1)."""

from __future__ import annotations

import asyncio
from functools import lru_cache
from typing import Annotated

from pydantic import BaseModel, Field, create_model
from pydantic_ai import Agent, BoolCriteria

from tagreview.tools import jev


def question(label: str) -> str:
    return f'Does this company operate in or build {label}?'


@lru_cache(maxsize=256)
def _agent(label: str) -> Agent[None, BaseModel]:
    """One single-field output type per label: a yes/no with what each answer means."""
    field = Annotated[
        bool,
        BoolCriteria(
            true=f'The company operates in or builds {label}.',
            false=f'Nothing the company does or sells is {label}.',
        ),
        Field(description=question(label)),
    ]
    output_type = create_model('Fit', __doc__=f'Does the company fit "{label}"?', fits=(field, ...))
    return Agent(output_type=output_type, model_settings={'timeout': jev.JEV_TIMEOUT_S})


def p_yes(answer: bool, confidence: float) -> float:
    """P(yes) from what Pydantic AI reports for a `bool` field.

    Jev answers a yes/no with the probability of yes. Pydantic AI thresholds it at 0.5 into the bool and reports
    `confidence` as the distance from that threshold, scaled to 0..1 (|p - 0.5| / 0.5), NOT as P(answer).
    So: True with confidence c means p = 0.5 + c/2; False with confidence c means p = 0.5 - c/2.
    """
    c = min(max(float(confidence), 0.0), 1.0)
    return 0.5 + c / 2 if answer else 0.5 - c / 2


async def ascore(text: str, label: str) -> float:
    """P(yes) that the company described by `text` operates in or builds `label`, rounded to 3 decimals."""
    result = await jev.run(_agent(label), text)
    return round(p_yes(result.output.fits, jev.confidence(result, 'fits')), 3)


def score(text: str, label: str) -> float:
    """Synchronous `ascore`."""
    return asyncio.run(ascore(text, label))
