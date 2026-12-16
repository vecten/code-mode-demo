"""classify_domain(text): Jev picks one tag of DOMAINS for a company description (demo 2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field, create_model
from pydantic_ai import Agent, Choices

from tagreview.tools import jev

# The tag vocabulary: the YC industries the data carries, plus the label a pivot to AI lands on.
DOMAINS: dict[str, str] = {
    'B2B': 'Software and services sold to businesses: SaaS, developer tools, sales, marketing, HR, operations.',
    'Consumer': 'Products sold to individual consumers: apps, social, media, retail, travel, food.',
    'Education': 'Learning, teaching, schools, courses and training.',
    'Fintech': 'Financial services: payments, banking, lending, insurance, investing, accounting, crypto.',
    'Government': 'Products for government, defence, public sector and civic use.',
    'Healthcare': 'Healthcare, medicine, biotech, pharma, health insurance and wellness.',
    'Industrials': 'Manufacturing, hardware, energy, climate, logistics, transport, agriculture, aerospace.',
    'Real Estate and Construction': 'Property, housing, construction and building.',
    'Artificial Intelligence': 'The main product is an AI or machine-learning system: models, agents, AI infrastructure or AI tools.',
}


@lru_cache(maxsize=1)
def _agent() -> Agent[None, BaseModel]:
    domain = Choices(DOMAINS, name='domain', description='The domain the company operates in.')
    output_type = create_model('Classification', __doc__='Which domain does this company operate in?',
                               domain=(domain, Field(description='Which domain does this company operate in?')))
    return Agent(output_type=output_type, model_settings={'timeout': jev.JEV_TIMEOUT_S})


async def classify_domain(text: str) -> dict[str, Any]:
    """{'label': one of DOMAINS, 'confidence': 0..1} for a company description."""
    result = await jev.run(_agent(), text)
    return {'label': result.output.domain, 'confidence': round(jev.confidence(result, 'domain'), 3)}
