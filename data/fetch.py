"""Download the YC company data from the yc-oss mirror, pinned to two fixed snapshots.

  uv run python data/fetch.py

The yc-oss project (github.com/yc-oss/api) republishes the public YC company directory as JSON once a day. The
demo pins two of those daily snapshots by commit, and checks each download against a SHA-256, so everyone who
clones the repo builds exactly the same data:

  profiles  4 Oct 2026  name, one-liner, long description, industry, batch
  sites     14 Dec 2026 website, status (Active / Inactive / Acquired), launch date

The mirror has no licence, so the downloads go to data/raw/, which is gitignored. data/build.py calls fetch()
itself when a file is missing; run this script on its own to download ahead of time or to check the files.
"""

from __future__ import annotations

import hashlib
import http.client
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / 'raw'
URL = 'https://raw.githubusercontent.com/yc-oss/api/{commit}/companies/all.json'

SNAPSHOTS = {
    'profiles': ('b85b59cd172dbad944dec2179b35fc4571696edc', 'f7b47b522860027babcbbba2e77102d9695bb7f157697fbd7f5ecbfe674a0a4a'),
    'sites': ('da53c613d1f5d212cb9fdbb3ee147025c7a716ed', '5db262e2fc8076fa020f011336bdd19e3ef7c97b1e38bda5519566a6a81bb1cd'),
}


def path_for(name: str) -> Path:
    commit, _ = SNAPSHOTS[name]
    return RAW / f'yc-{name}-{commit[:12]}.json'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str) -> Path:
    """Path to the snapshot, downloading it first if it is missing or does not match its hash."""
    commit, digest = SNAPSHOTS[name]
    path = path_for(name)
    if path.exists() and sha256(path) == digest:
        return path
    RAW.mkdir(parents=True, exist_ok=True)
    url = URL.format(commit=commit)
    for attempt in range(1, 4):
        print(f'downloading {name} snapshot {commit[:12]} (attempt {attempt}) ...', file=sys.stderr)
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
        except (OSError, http.client.HTTPException) as e:  # a cut-off download raises IncompleteRead
            print(f'  failed: {e!r}', file=sys.stderr)
            continue
        got = hashlib.sha256(data).hexdigest()
        if got == digest:
            break
        print(f'  SHA-256 {got} does not match the pinned {digest}', file=sys.stderr)
    else:
        raise SystemExit(f'could not download {url} with the pinned SHA-256')
    path.write_bytes(data)
    return path


def main() -> None:
    for name in SNAPSHOTS:
        print(f'{name}: {fetch(name).relative_to(RAW.parent.parent)} ok')


if __name__ == '__main__':
    main()
