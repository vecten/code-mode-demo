"""site_status(url): a website's status from the cached live profiles (data/live_profiles.json)."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from tagreview import config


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
    path = Path(profiles_path or config.PROFILES_PATH)
    unknown = {'status': 'unknown', 'last_archive_date': None}
    if not path.exists():
        return unknown
    by_url, by_host = _index(str(path), path.stat().st_mtime_ns)
    key = normalise_url(url)
    profile = by_url.get(key) or by_host.get(_host(key))
    if profile is None:
        return unknown
    return {'status': profile['site_status'], 'last_archive_date': profile['last_archive_date']}
