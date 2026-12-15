"""Tests for measure/claude_sessions.py, run against synthetic fixtures."""

import csv
import io
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIXTURES = os.path.join(HERE, "fixtures")
SCRIPT = os.path.join(ROOT, "measure", "claude_sessions.py")
sys.path.insert(0, os.path.join(ROOT, "measure"))

import claude_sessions as cs  # noqa: E402

BASIC = os.path.join(FIXTURES, "sess-basic.jsonl")
CODEMODE = os.path.join(FIXTURES, "sess-codemode.jsonl")


def run_cli(*args):
    out = subprocess.run(
        [sys.executable, SCRIPT, *args], capture_output=True, text=True, check=True
    )
    return out.stdout


# --- basic session ---------------------------------------------------------


def test_basic_turns_dedupe_split_messages_and_skip_sidechain_and_synthetic():
    s = cs.summarize_file(BASIC)
    assert s.session_id == "sess-basic"
    # msg_1 is split over two lines; msg_side is a sidechain; msg_synth is synthetic.
    assert s.model_turns == 3


def test_basic_tool_calls():
    s = cs.summarize_file(BASIC)
    assert s.top_level_tool_calls == 3
    assert s.nested_tool_calls == 0
    assert s.tool_calls == 3
    assert s.mcp_tool_calls == 1
    assert s.tools == {"Bash": 2, "mcp__srv__do": 1}


def test_basic_tokens_summed_once_per_message_id():
    s = cs.summarize_file(BASIC)
    assert s.input_tokens == 15
    assert s.cache_creation_input_tokens == 150
    assert s.cache_read_input_tokens == 3300
    assert s.output_tokens == 55
    assert s.total_input_tokens == 15 + 150 + 3300


def test_basic_timestamps_wall_time_and_models():
    s = cs.summarize_file(BASIC)
    assert s.first_ts == "2026-12-01T09:59:59.000Z"
    assert s.last_ts == "2026-12-01T10:00:12.000Z"
    # first user message 10:00:00 -> last real assistant message 10:00:10
    assert s.wall_seconds == 10.0
    assert s.models == ["claude-opus-5-5", "claude-sonnet-5-5"]


def test_include_sidechains_adds_sidechain_records_and_subagent_files():
    s = cs.summarize_file(BASIC, include_sidechains=True)
    assert s.model_turns == 5
    assert s.tools == {"Bash": 2, "mcp__srv__do": 1, "Read": 1, "Grep": 1}
    assert s.input_tokens == 15 + 1 + 7
    assert s.output_tokens == 55 + 1 + 9


# --- code mode -------------------------------------------------------------


def test_codemode_nested_calls_all_forms_deduped():
    s = cs.summarize_file(CODEMODE)
    assert s.top_level_tool_calls == 1  # the Code call
    # n_1, n_2 (caller), n_3 (parentToolUseID), n_4 + unnamed Bash (toolUseResult)
    assert s.nested_tool_calls == 5
    assert s.tool_calls == 6
    assert s.mcp_tool_calls == 3
    assert s.tools == {
        "Code": 1,
        "mcp__srv__list": 1,
        "mcp__srv__get": 2,
        "Read": 1,
        "Bash": 1,
    }


def test_codemode_nested_records_are_not_model_turns():
    s = cs.summarize_file(CODEMODE)
    assert s.model_turns == 2
    assert (s.input_tokens, s.cache_creation_input_tokens) == (6, 200)
    assert (s.cache_read_input_tokens, s.output_tokens) == (200, 50)
    assert s.wall_seconds == 9.5


def test_code_tool_name_is_configurable():
    # If "Code" is not a Code Mode tool, forms 2 and 3 no longer apply; form 1
    # (non-direct caller) still does.
    s = cs.summarize_file(CODEMODE, code_tools=["SomethingElse"])
    assert s.top_level_tool_calls == 1
    assert s.nested_tool_calls == 2


# --- path resolution -------------------------------------------------------


def test_resolve_project_dir_and_since():
    files = cs.resolve_paths([FIXTURES], None)
    assert [os.path.basename(f) for f in files] == ["sess-basic.jsonl", "sess-codemode.jsonl"]
    since = cs.parse_ts("2026-12-02T00:00:00Z")
    files = cs.resolve_paths([FIXTURES], since)
    assert [os.path.basename(f) for f in files] == ["sess-codemode.jsonl"]


def test_resolve_session_id(tmp_path):
    proj = tmp_path / "-some-project"
    proj.mkdir()
    shutil.copy(BASIC, proj / "sess-basic.jsonl")
    files = cs.resolve_paths(["sess-basic"], None, projects_dir=str(tmp_path))
    assert files == [str(proj / "sess-basic.jsonl")]
    with pytest.raises(SystemExit):
        cs.resolve_paths(["no-such-session"], None, projects_dir=str(tmp_path))


# --- CLI output ------------------------------------------------------------


def test_cli_json_with_labels():
    data = json.loads(run_cli(BASIC, CODEMODE, "--json", "--label", "A1=sess-basic",
                              "--label", "C1=sess-codemode"))
    assert [d["label"] for d in data] == ["A1", "C1"]
    assert data[1]["nested_tool_calls"] == 5
    assert data[0]["total_input_tokens"] == 3465


def test_cli_csv():
    rows = list(csv.DictReader(io.StringIO(run_cli(BASIC, CODEMODE, "--csv"))))
    assert rows[0]["session_id"] == "sess-basic"
    assert rows[0]["model_turns"] == "3"
    assert rows[1]["tools_by_name"] == "Bash=1;Code=1;Read=1;mcp__srv__get=2;mcp__srv__list=1"


def test_cli_table():
    out = run_cli(BASIC, CODEMODE, "--label", "B2=sess-codemode")
    lines = out.splitlines()
    assert lines[0].split()[:3] == ["label", "session", "first"]
    assert "B2" in out and "sess-basic" in out
    assert "tool calls by name:" in out


def test_cli_sidechains_flag():
    data = json.loads(run_cli(FIXTURES, "--json", "--include-sidechains"))
    assert data[0]["model_turns"] == 5
