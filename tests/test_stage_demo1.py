import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'measure'))
import stage_demo1  # noqa: E402


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / 'repo'
    (repo / 'demo1').mkdir(parents=True)
    (repo / 'demo1' / 'companies.csv').write_text('id,name,website,description\na,A,https://a.example,x\n')
    (repo / '.env').write_text('TYPESAFE_API_KEY=test\n')
    return repo


def test_stage_writes_only_csv_and_absolute_mcp_config(tmp_path):
    repo = _repo(tmp_path)
    target = stage_demo1.stage(tmp_path / 'out', repo=repo)
    assert sorted(p.name for p in target.iterdir()) == ['.mcp.json', 'companies.csv']
    server = json.loads((target / '.mcp.json').read_text())['mcpServers']['yc']
    assert Path(server['command']).is_absolute()
    assert server['args'][server['args'].index('--directory') + 1] == str(repo)
    assert '..' not in ' '.join(server['args'])


def test_stage_refuses_target_inside_repo(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(SystemExit):
        stage_demo1.stage(repo / 'demo1' / 'staged', repo=repo)
