#!/usr/bin/env python3
"""Summarise Claude Code session transcripts (JSONL) for the results table.

Claude Code writes one JSONL file per session under
``~/.claude/projects/<project-slug>/<session-id>.jsonl``. This script reads
those files and prints, per session: timestamps, wall time, model turns,
tool calls (top-level and nested), token usage and the models seen.

Usage:
    python3 measure/claude_sessions.py PATH [PATH ...] [--json | --csv]
        [--label NAME=SESSION_ID ...] [--since ISO8601] [--include-sidechains]

PATH may be a .jsonl file, a session id (looked up under
~/.claude/projects/*/), or a project directory (every session in it).

Counting rules:
- Model turns are distinct assistant API responses. One response can be split
  over several JSONL lines that share ``message.id``; they count once.
- Tokens are summed over distinct ``message.id`` values (per field, the largest
  value seen for that id, so a partial usage on an early line is not added).
- Top-level tool calls are ``tool_use`` / ``server_tool_use`` blocks the model
  emitted itself (no ``caller``, or ``caller.type == "direct"``).
- Nested tool calls are calls made from inside a Code Mode script. Code Mode
  transcripts were not available when this was written, so these forms are
  recognised (all unverified against a real Code Mode run):
    1. a ``tool_use`` block whose ``caller.type`` is not ``"direct"`` (the
       field the Anthropic API uses for programmatic tool calls; real
       transcripts already carry ``caller: {"type": "direct"}``);
    2. a ``tool_use`` block in a non-sidechain record that carries
       ``parentToolUseID`` / ``parent_tool_use_id`` pointing at a call to a
       Code Mode tool (see ``--code-tool``);
    3. a list of calls inside the ``toolUseResult`` of a Code Mode tool
       result, under ``toolCalls`` / ``tool_calls`` / ``calls`` /
       ``nestedToolCalls``, whose items have a ``name`` / ``tool`` /
       ``toolName``.
  Nested calls are deduplicated by their id when they have one.
- Sidechain records (``isSidechain: true``) and subagent files
  (``<session-id>/subagents/*.jsonl``) are skipped unless
  ``--include-sidechains`` is given.

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterable, Iterator

PROJECTS_DIR = os.path.expanduser("~/.claude/projects")

# Tool names treated as the Code Mode entry point for nested-call forms 2 and 3.
DEFAULT_CODE_TOOLS = ("Code", "CodeMode", "code", "REPL", "code_execution")

USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)

NESTED_LIST_KEYS = ("toolCalls", "tool_calls", "calls", "nestedToolCalls")
NESTED_NAME_KEYS = ("name", "tool", "toolName", "tool_name")
PARENT_KEYS = ("parentToolUseID", "parent_tool_use_id", "parentToolUseId")
TOOL_BLOCK_TYPES = ("tool_use", "server_tool_use")


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------


@dataclass
class SessionStats:
    session_id: str
    path: str
    label: str = ""
    first_ts: str | None = None
    last_ts: str | None = None
    first_user_ts: str | None = None
    last_assistant_ts: str | None = None
    model_turns: int = 0
    top_level_tool_calls: int = 0
    nested_tool_calls: int = 0
    mcp_tool_calls: int = 0
    tools: dict[str, int] = field(default_factory=dict)
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0
    models: list[str] = field(default_factory=list)

    @property
    def tool_calls(self) -> int:
        return self.top_level_tool_calls + self.nested_tool_calls

    @property
    def total_input_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    @property
    def wall_seconds(self) -> float | None:
        start = parse_ts(self.first_user_ts)
        end = parse_ts(self.last_assistant_ts)
        if start is None or end is None:
            return None
        return round((end - start).total_seconds(), 3)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "session_id": self.session_id,
            "path": self.path,
            "first_ts": self.first_ts,
            "last_ts": self.last_ts,
            "wall_seconds": self.wall_seconds,
            "model_turns": self.model_turns,
            "tool_calls": self.tool_calls,
            "top_level_tool_calls": self.top_level_tool_calls,
            "nested_tool_calls": self.nested_tool_calls,
            "mcp_tool_calls": self.mcp_tool_calls,
            "tools": dict(sorted(self.tools.items())),
            "input_tokens": self.input_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "total_input_tokens": self.total_input_tokens,
            "output_tokens": self.output_tokens,
            "models": list(self.models),
        }


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def parse_ts(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        ts = datetime.fromisoformat(text)
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts


def iter_records(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def subagent_files(path: str) -> list[str]:
    """Separate agent transcripts that belong to a session file."""
    stem = os.path.splitext(path)[0]
    return sorted(glob.glob(os.path.join(stem, "subagents", "*.jsonl")))


def _content_blocks(rec: dict) -> list[dict]:
    msg = rec.get("message")
    if not isinstance(msg, dict):
        return []
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict)]


def _is_nested_caller(block: dict) -> bool:
    caller = block.get("caller")
    if not isinstance(caller, dict):
        return False
    ctype = caller.get("type")
    return bool(ctype) and ctype != "direct"


def _parent_id(rec: dict) -> str | None:
    for key in PARENT_KEYS:
        val = rec.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def _nested_from_result(result) -> list[tuple[str | None, str]]:
    """(id, name) pairs listed in a Code Mode tool result's toolUseResult."""
    out: list[tuple[str | None, str]] = []
    if not isinstance(result, dict):
        return out
    for key in NESTED_LIST_KEYS:
        items = result.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            name = next(
                (item[k] for k in NESTED_NAME_KEYS if isinstance(item.get(k), str)),
                None,
            )
            if name:
                cid = item.get("id") or item.get("tool_use_id")
                out.append((cid if isinstance(cid, str) else None, name))
    return out


Stamp = tuple  # (datetime, original string)


def _earlier(cur: Stamp | None, new: Stamp) -> Stamp:
    return new if cur is None or new[0] < cur[0] else cur


def _later(cur: Stamp | None, new: Stamp) -> Stamp:
    return new if cur is None or new[0] > cur[0] else cur


def summarize(
    paths: Iterable[str],
    session_id: str,
    include_sidechains: bool = False,
    code_tools: Iterable[str] = DEFAULT_CODE_TOOLS,
) -> SessionStats:
    """Summarise one session made of one or more JSONL files."""
    paths = list(paths)
    code_tools = set(code_tools)
    stats = SessionStats(session_id=session_id, path=paths[0] if paths else "")

    usage_by_msg: dict[str, dict[str, int]] = {}
    turn_ids: set[str] = set()
    anon_turns = 0
    seen_calls: set[str] = set()  # tool-call ids already counted
    code_call_ids: set[str] = set()  # ids of calls to a Code Mode tool
    pending_parent: list[tuple[str, dict]] = []  # (parent id, block)
    pending_results: list[tuple[str, object]] = []  # (tool_use_id, toolUseResult)
    models: list[str] = []

    def count(name: str, nested: bool, cid: str | None) -> None:
        if cid:
            if cid in seen_calls:
                return
            seen_calls.add(cid)
        if nested:
            stats.nested_tool_calls += 1
        else:
            stats.top_level_tool_calls += 1
        stats.tools[name] = stats.tools.get(name, 0) + 1
        if name.startswith("mcp__"):
            stats.mcp_tool_calls += 1

    first = last = first_user = last_assistant = None
    records: list[dict] = []
    for p in paths:
        records.extend(iter_records(p))

    for rec in records:
        if rec.get("isSidechain") and not include_sidechains:
            continue
        rtype = rec.get("type")
        raw_ts = rec.get("timestamp")
        ts = parse_ts(raw_ts)
        if ts is not None:
            first = _earlier(first, (ts, raw_ts))
            last = _later(last, (ts, raw_ts))

        if rtype == "user":
            if ts is not None:
                first_user = _earlier(first_user, (ts, raw_ts))
            tur = rec.get("toolUseResult")
            if tur is not None:
                for b in _content_blocks(rec):
                    if b.get("type") == "tool_result" and b.get("tool_use_id"):
                        pending_results.append((b["tool_use_id"], tur))
            continue

        if rtype != "assistant":
            continue
        msg = rec.get("message")
        if not isinstance(msg, dict):
            continue
        model = msg.get("model")
        # Claude Code writes "<synthetic>" assistant records (interrupts, API
        # errors) itself; they are not API responses.
        if model == "<synthetic>":
            continue

        if ts is not None:
            last_assistant = _later(last_assistant, (ts, raw_ts))

        if isinstance(model, str) and model:
            if model not in models:
                models.append(model)

        mid = msg.get("id")
        parent = _parent_id(rec)
        # A record tied to a parent tool call is a nested script step, not a
        # model turn of this session.
        if parent is None:
            if isinstance(mid, str) and mid:
                turn_ids.add(mid)
            else:
                anon_turns += 1
            usage = msg.get("usage")
            if isinstance(usage, dict):
                key = mid if isinstance(mid, str) and mid else f"_anon{anon_turns}"
                slot = usage_by_msg.setdefault(key, {f: 0 for f in USAGE_FIELDS})
                for f in USAGE_FIELDS:
                    v = usage.get(f)
                    if isinstance(v, int) and v > slot[f]:
                        slot[f] = v

        for b in _content_blocks(rec):
            if b.get("type") not in TOOL_BLOCK_TYPES:
                continue
            name = b.get("name") or "?"
            cid = b.get("id") if isinstance(b.get("id"), str) else None
            if name in code_tools and cid:
                code_call_ids.add(cid)
            if parent is not None:
                pending_parent.append((parent, b))
                continue
            count(name, _is_nested_caller(b), cid)

    # Form 2: records hanging off a Code Mode tool call.
    for parent, b in pending_parent:
        if parent in code_call_ids:
            cid = b.get("id") if isinstance(b.get("id"), str) else None
            count(b.get("name") or "?", True, cid)

    # Form 3: call lists inside a Code Mode tool's result.
    for tool_use_id, tur in pending_results:
        if tool_use_id in code_call_ids:
            for cid, name in _nested_from_result(tur):
                count(name, True, cid)

    stats.first_ts = first[1] if first else None
    stats.last_ts = last[1] if last else None
    stats.first_user_ts = first_user[1] if first_user else None
    stats.last_assistant_ts = last_assistant[1] if last_assistant else None
    stats.model_turns = len(turn_ids) + anon_turns
    for slot in usage_by_msg.values():
        for f in USAGE_FIELDS:
            setattr(stats, f, getattr(stats, f) + slot[f])
    stats.models = models
    return stats


# --------------------------------------------------------------------------
# Path resolution
# --------------------------------------------------------------------------


def find_session_file(session_id: str, projects_dir: str = PROJECTS_DIR) -> str | None:
    matches = sorted(glob.glob(os.path.join(projects_dir, "*", f"{session_id}.jsonl")))
    if not matches:
        return None
    # The same id can exist in several projects (e.g. relocated); take the largest.
    return max(matches, key=os.path.getsize)


def resolve_paths(
    args: list[str], since: datetime | None, projects_dir: str = PROJECTS_DIR
) -> list[str]:
    """Turn CLI PATH arguments into a list of session JSONL files."""
    files: list[str] = []
    for arg in args:
        if os.path.isdir(arg):
            found = sorted(glob.glob(os.path.join(arg, "*.jsonl")))
            if since is not None:
                found = [f for f in found if _first_ts_at_or_after(f, since)]
            files.extend(found)
        elif os.path.isfile(arg):
            files.append(arg)
        else:
            found = find_session_file(arg, projects_dir)
            if found is None:
                raise SystemExit(f"error: not a file, directory or known session id: {arg}")
            files.append(found)
    # Keep order, drop duplicates.
    seen: set[str] = set()
    out = []
    for f in files:
        key = os.path.realpath(f)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _first_ts_at_or_after(path: str, since: datetime) -> bool:
    for rec in iter_records(path):
        ts = parse_ts(rec.get("timestamp"))
        if ts is not None:
            return ts >= since
    return False


def summarize_file(
    path: str, include_sidechains: bool = False, code_tools: Iterable[str] = DEFAULT_CODE_TOOLS
) -> SessionStats:
    session_id = os.path.splitext(os.path.basename(path))[0]
    paths = [path]
    if include_sidechains:
        paths += subagent_files(path)
    stats = summarize(paths, session_id, include_sidechains, code_tools)
    stats.path = path
    return stats


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

TABLE_COLUMNS = [
    ("label", "label"),
    ("session_id", "session"),
    ("first_ts", "first"),
    ("last_ts", "last"),
    ("wall_seconds", "wall_s"),
    ("model_turns", "turns"),
    ("tool_calls", "tools"),
    ("top_level_tool_calls", "top"),
    ("nested_tool_calls", "nested"),
    ("mcp_tool_calls", "mcp"),
    ("input_tokens", "in"),
    ("cache_creation_input_tokens", "cache_w"),
    ("cache_read_input_tokens", "cache_r"),
    ("total_input_tokens", "in_total"),
    ("output_tokens", "out"),
    ("models", "models"),
]

CSV_COLUMNS = [c for c, _ in TABLE_COLUMNS] + ["tools_by_name", "path"]


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ",".join(value)
    if isinstance(value, float):
        return f"{value:.1f}"
    return str(value)


def _short_ts(value: str | None) -> str:
    ts = parse_ts(value)
    return ts.strftime("%Y-%m-%d %H:%M:%S") if ts else ""


def format_table(rows: list[SessionStats]) -> str:
    use_label = any(r.label for r in rows)
    cols = [c for c in TABLE_COLUMNS if use_label or c[0] != "label"]
    header = [h for _, h in cols]
    body = []
    for r in rows:
        d = r.to_dict()
        line = []
        for key, _ in cols:
            if key in ("first_ts", "last_ts"):
                line.append(_short_ts(d[key]))
            else:
                line.append(_cell(d[key]))
        body.append(line)
    widths = [max(len(header[i]), *(len(b[i]) for b in body)) if body else len(header[i])
              for i in range(len(header))]
    numeric = {"wall_s", "turns", "tools", "top", "nested", "mcp", "in", "cache_w",
               "cache_r", "in_total", "out"}

    def fmt(line: list[str]) -> str:
        parts = []
        for i, cell in enumerate(line):
            parts.append(cell.rjust(widths[i]) if header[i] in numeric else cell.ljust(widths[i]))
        return "  ".join(parts).rstrip()

    out = [fmt(header), fmt(["-" * w for w in widths])]
    out += [fmt(b) for b in body]
    out.append("")
    out.append("tool calls by name:")
    for r in rows:
        name = r.label or r.session_id
        tools = ", ".join(f"{k}={v}" for k, v in sorted(r.tools.items(), key=lambda kv: (-kv[1], kv[0])))
        out.append(f"  {name}: {tools or '(none)'}")
    return "\n".join(out)


def format_csv(rows: list[SessionStats]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in rows:
        d = r.to_dict()
        tools = ";".join(f"{k}={v}" for k, v in sorted(r.tools.items()))
        w.writerow([_cell(d[c]) for c, _ in TABLE_COLUMNS] + [tools, d["path"]])
    return buf.getvalue()


def format_json(rows: list[SessionStats]) -> str:
    return json.dumps([r.to_dict() for r in rows], indent=2)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_labels(items: list[str]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for item in items:
        name, sep, sid = item.partition("=")
        if not sep or not name or not sid:
            raise SystemExit(f"error: --label expects NAME=SESSION_ID, got {item!r}")
        labels[sid] = name
    return labels


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Summarise Claude Code session transcripts (JSONL).",
    )
    p.add_argument("paths", nargs="+", metavar="PATH",
                   help=".jsonl file, session id, or project directory")
    fmt = p.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="print JSON")
    fmt.add_argument("--csv", action="store_true", help="print CSV")
    p.add_argument("--label", action="append", default=[], metavar="NAME=SESSION_ID",
                   help="attach a label (e.g. A1) to a session id; repeatable")
    p.add_argument("--since", metavar="ISO8601",
                   help="for project directories: only sessions whose first timestamp is at or after this")
    p.add_argument("--include-sidechains", action="store_true",
                   help="include sidechain records and subagent transcript files")
    p.add_argument("--code-tool", action="append", default=None, metavar="NAME",
                   help="tool name that runs Code Mode scripts (repeatable; default: "
                   + ", ".join(DEFAULT_CODE_TOOLS) + ")")
    p.add_argument("--projects-dir", default=PROJECTS_DIR, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    since = None
    if args.since:
        since = parse_ts(args.since)
        if since is None:
            raise SystemExit(f"error: --since is not an ISO 8601 timestamp: {args.since}")
    labels = parse_labels(args.label)
    code_tools = tuple(args.code_tool) if args.code_tool else DEFAULT_CODE_TOOLS

    files = resolve_paths(args.paths, since, args.projects_dir)
    rows = []
    for f in files:
        s = summarize_file(f, args.include_sidechains, code_tools)
        s.label = labels.get(s.session_id, "")
        rows.append(s)

    if args.json:
        print(format_json(rows))
    elif args.csv:
        sys.stdout.write(format_csv(rows))
    else:
        print(format_table(rows) if rows else "no sessions found")
    return 0


if __name__ == "__main__":
    sys.exit(main())
