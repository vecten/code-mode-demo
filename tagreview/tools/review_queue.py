"""propose_tag_change: the only write, and it only appends to a review queue for a person to approve."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tagreview import config
from tagreview.tools.classify import DOMAINS
from tagreview.tools.companies import query_companies


def propose_tag_change(company_id: str, new_tag: str, evidence: str, run_id: str | None = None,
                       queue_path: Path | None = None, db_path: Path | None = None) -> dict[str, Any]:
    """Append a proposal to the review queue. Changes no tag itself."""
    if new_tag not in DOMAINS:
        raise ValueError(f'{new_tag!r} is not a tag. Tags: {", ".join(DOMAINS)}.')
    rows = query_companies('SELECT tag FROM companies WHERE id = ?', db_path, (company_id,))
    if not rows:
        raise ValueError(f'No company with id {company_id!r}.')
    proposal = {'proposal_id': uuid.uuid4().hex[:8], 'run_id': run_id, 'company_id': company_id,
                'current_tag': rows[0]['tag'], 'new_tag': new_tag, 'evidence': evidence,
                'proposed_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    with open(Path(queue_path or config.QUEUE_PATH), 'a') as f:
        f.write(json.dumps(proposal, ensure_ascii=False) + '\n')
    return {'queued': True, 'proposal_id': proposal['proposal_id'], 'status': 'awaiting approval'}


def read_queue(run_id: str | None = None, queue_path: Path | None = None) -> list[dict[str, Any]]:
    """The queued proposals, all of them or one run's."""
    path = Path(queue_path or config.QUEUE_PATH)
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in rows if run_id is None or r.get('run_id') == run_id]
