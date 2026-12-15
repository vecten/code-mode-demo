"""Tool code shared by the MCP server and the ground-truth scripts.

Demo 1: `score` (asks the decision model Jev a yes/no question and returns P(yes)) and
`site_status` (looks a website up in data/live_profiles.json).

Demo 2 will add query_companies, fetch_live_profile, classify_domain and propose_tag_change here.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from functools import lru_cache

# Pydantic AI prints a first-run banner and checks for updates over the network; neither belongs in an MCP stdio
# server or in a timed run.
os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field, create_model
from pydantic_ai import Agent, BoolCriteria
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.models import Model

ROOT = Path(__file__).resolve().parent.parent
PROFILES_PATH = ROOT / 'data' / 'live_profiles.json'

JEV_MODEL = 'jev-latest'
JEV_TIMEOUT_S = 10.0
ATTEMPTS = 4  # on top of the TypeSafe SDK's own two retries
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


# --- score -------------------------------------------------------------------------------------------------------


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
    return Agent(output_type=output_type, model_settings={'timeout': JEV_TIMEOUT_S})


_loop_model: tuple[asyncio.AbstractEventLoop, Model] | None = None


def _model() -> Model:
    """One Jev model (one HTTP connection pool) per event loop; reads TYPESAFE_API_KEY from the environment."""
    global _loop_model
    loop = asyncio.get_running_loop()
    if _loop_model is None or _loop_model[0] is not loop:
        from pydantic_ai.models.typesafe import TypeSafeModel

        _loop_model = (loop, TypeSafeModel(JEV_MODEL))
    return _loop_model[1]


def p_yes(answer: bool, confidence: float) -> float:
    """P(yes) from what Pydantic AI reports for a `bool` field.

    Jev answers a yes/no with the probability of yes. Pydantic AI thresholds it at 0.5 into the bool and reports
    `confidence` as the distance from that threshold, scaled to 0..1 (|p - 0.5| / 0.5), NOT as P(answer).
    So: True with confidence c means p = 0.5 + c/2; False with confidence c means p = 0.5 - c/2.
    """
    c = min(max(float(confidence), 0.0), 1.0)
    return 0.5 + c / 2 if answer else 0.5 - c / 2


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, ModelHTTPError):
        return exc.status_code in RETRYABLE_STATUS
    return isinstance(exc, (ModelAPIError, asyncio.TimeoutError, TimeoutError))


async def ascore(text: str, label: str) -> float:
    """P(yes) that the company described by `text` operates in or builds `label`, rounded to 3 decimals."""
    agent = _agent(label)
    for attempt in range(ATTEMPTS):
        try:
            result = await agent.run(text, model=_model())
            break
        except Exception as exc:
            if attempt == ATTEMPTS - 1 or not _retryable(exc):
                raise
            await asyncio.sleep(0.5 * 2**attempt + random.random() * 0.25)
    confidence = (result.response.provider_details or {}).get('confidence', {}).get('fits')
    if confidence is None:
        raise RuntimeError('Jev returned no confidence for the yes/no question')
    return round(p_yes(result.output.fits, confidence), 3)


def score(text: str, label: str) -> float:
    """Synchronous `ascore`."""
    return asyncio.run(ascore(text, label))


# --- site_status ---------------------------------------------------------------------------------------------------


def normalise_url(url: str) -> str:
    """Lowercase, no scheme, no leading www., no query/fragment, no trailing slash: 'https://www.A.com/' -> 'a.com'."""
    u = url.strip().lower()
    u = re.sub(r'^[a-z][a-z0-9+.-]*://', '', u)
    u = re.split(r'[?#]', u, maxsplit=1)[0]
    if u.startswith('www.'):
        u = u[4:]
    return u.rstrip('/')


def _host(normalised: str) -> str:
    return normalised.split('/', 1)[0]


@lru_cache(maxsize=4)
def _index(path: str, mtime_ns: int) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """By normalised URL, and by host for the hosts only one profile has. Rebuilt when the file changes."""
    profiles = json.loads(Path(path).read_text())
    by_url: dict[str, dict[str, Any]] = {}
    by_host: dict[str, list[dict[str, Any]]] = {}
    for profile in profiles.values():
        key = normalise_url(profile['website'])
        by_url[key] = profile
        by_host.setdefault(_host(key), []).append(profile)
    return by_url, {h: ps[0] for h, ps in by_host.items() if len(ps) == 1}


def site_status(url: str, profiles_path: Path | None = None) -> dict[str, Any]:
    """{'status': live|dead|redirected|unknown, 'last_archive_date': 'YYYY-MM-DD' | None} for a website URL."""
    path = Path(profiles_path or PROFILES_PATH)
    unknown = {'status': 'unknown', 'last_archive_date': None}
    if not path.exists():
        return unknown
    by_url, by_host = _index(str(path), path.stat().st_mtime_ns)
    key = normalise_url(url)
    profile = by_url.get(key) or by_host.get(_host(key))
    if profile is None:
        return unknown
    return {'status': profile['site_status'], 'last_archive_date': profile['last_archive_date']}
