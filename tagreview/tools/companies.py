"""Read access to the company data: SQL over the companies table, and the cached live profiles."""

from __future__ import annotations

import json
import re
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any

from tagreview import config

MAX_ROWS = 1000


def query_companies(sql: str, db_path: Path | None = None, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Run one read-only SQL query (SQLite) and return the rows as dicts, at most MAX_ROWS."""
    if not re.match(r'\s*(select|with)\b', sql, re.IGNORECASE):
        raise ValueError('Only SELECT (or WITH ... SELECT) queries are allowed.')
    with sqlite3.connect(f'file:{Path(db_path or config.DB_PATH)}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(sql, params).fetchmany(MAX_ROWS + 1)
    db.close()
    if len(rows) > MAX_ROWS:
        raise ValueError(f'The query returned more than {MAX_ROWS} rows; narrow it or aggregate in SQL.')
    return [dict(r) for r in rows]


@lru_cache(maxsize=4)
def _profiles(path: str, mtime_ns: int) -> dict[str, dict[str, Any]]:
    return json.loads(Path(path).read_text())


def fetch_live_profile(company_id: str, profiles_path: Path | None = None) -> dict[str, Any]:
    """What the company says about itself today: {company_id, website, current_description}."""
    path = Path(profiles_path or config.PROFILES_PATH)
    profile = _profiles(str(path), path.stat().st_mtime_ns).get(company_id) if path.exists() else None
    if profile is None:
        raise ValueError(f'No live profile for company id {company_id!r}.')
    return {'company_id': company_id, 'website': profile['website'], 'current_description': profile['current_description']}
