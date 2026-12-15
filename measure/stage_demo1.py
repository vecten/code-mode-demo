"""Stage the Demo 1 working folder outside the repo.

  uv run python measure/stage_demo1.py [TARGET]      # default: ~/yc-scoring

Started inside the repo's demo1/, a Claude Code session can `cd ..` and read the answer
(measure/ground_truth_demo1.json), the tool code or .env, so the three-arm comparison would
measure nothing. The staged folder holds only companies.csv and a .mcp.json whose server is
started by absolute path, with the decision-model key passed to that process only.
Re-running replaces the two files and leaves anything else in TARGET alone.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = Path.home() / 'yc-scoring'


def mcp_config(uv: str, repo: Path) -> dict:
    return {
        'mcpServers': {
            'yc': {
                'type': 'stdio',
                'command': uv,
                'args': ['run', '--quiet', '--directory', str(repo), '--env-file', '.env', 'python', 'mcp_server.py'],
            }
        }
    }


def stage(target: Path, repo: Path = REPO) -> Path:
    csv = repo / 'demo1' / 'companies.csv'
    if not csv.exists():
        sys.exit(f'{csv} is missing: run the build first (see README).')
    if not (repo / '.env').exists():
        sys.exit(f'{repo / ".env"} is missing: it must hold TYPESAFE_API_KEY.')
    uv = shutil.which('uv')
    if uv is None:
        sys.exit('uv is not on PATH.')
    target = target.expanduser().resolve()
    if target == repo or repo in target.parents:
        sys.exit(f'{target} is inside the repo; stage it outside so a session cannot reach the answer.')
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(csv, target / 'companies.csv')
    (target / '.mcp.json').write_text(json.dumps(mcp_config(uv, repo), indent=2) + '\n')
    return target


def main() -> None:
    target = stage(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TARGET)
    print(f'Staged {target}: companies.csv, .mcp.json')
    print(f'Start each session with:\n  cd {target} && CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1 claude --permission-mode auto --model claude-opus-5-5')


if __name__ == '__main__':
    main()
