#!/usr/bin/env python3
"""Summarise Claude Code session transcripts (JSONL) for the results table.

Claude Code writes one JSONL file per session under
``~/.claude/projects/<project-slug>/<session-id>.jsonl``. This script reads
those files and prints, per session: timestamps, wall time, model turns,
tool calls (top-level and nested), token usage, the models seen, and a
``leaks`` audit count.

Usage:
    python3 measure/claude_sessions.py PATH [PATH ...] [--json | --csv]
        [--label NAME=SESSION_ID ...] [--since ISO8601] [--include-sidechains]
        [--leak-pattern TEXT ...]

PATH may be a .jsonl file, a session id (looked up under
~/.claude/projects/*/), or a project directory (every session in it).

Counting rules (checked against a Claude Code 2.1.341 Code Mode transcript,
CLAUDE_CODE_EXPERIMENTAL_CODE_MODE=1):
- Only ``user`` and ``assistant`` records are read. Other record types (for
  example ``api-request-blob``, which repeats the tool_use blocks sent back to
  the API) are ignored, so nothing is counted twice.
- Model turns are distinct ``message.id`` values over non-virtual assistant
  records. One API response is split over several JSONL lines that share the
  id. Token usage comes from those records only, summed once per id.
  Assistant records with model ``<synthetic>`` that are not virtual (interrupts,
  API errors written by Claude Code) are not API responses and are skipped.
- Top-level tool calls are ``tool_use`` blocks in non-virtual assistant
  records: the calls the model made itself (Code Mode: ``REPL``, ``Poll``).
- Nested tool calls are ``tool_use`` blocks in records with
  ``isVirtual: true``. Code Mode writes each call made from inside a REPL
  script as a virtual assistant record (model ``<synthetic>``, all-zero usage)
  followed by a virtual user record with the result.
- Both kinds are deduplicated by tool_use id and broken down by tool name; MCP
  tools (names starting ``mcp__``) are counted separately for each kind.
- ``leaks`` counts tool calls (top-level or nested) whose input mentions any
  leak pattern: runs where the model looked at the answer or the tool code
  instead of using the MCP tool. A pattern that is a directory containing the
  session's working directory (such as the repo root) does not match a path
  inside that working directory, so reading the task's own files is not a leak.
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

USAGE_FIELDS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)

DEFAULT_LEAK_PATTERNS = (
    ".env",
    "ground_truth",
    "scores_cache",
    "live_profiles",
    "companies.db",
    "tagreview",
    "mcp_server.py",
    # This checkout, wherever it is cloned.
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)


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
    tools_top: dict[str, int] = field(default_factory=dict)
    tools_nested: dict[str, int] = field(default_factory=dict)
    leak_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    output_tokens: int = 0
    models: list[str] = field(default_factory=list)

    @property
    def top_level_tool_calls(self) -> int:
        return sum(self.tools_top.values())

    @property
    def nested_tool_calls(self) -> int:
        return sum(self.tools_nested.values())

    @property
    def tool_calls(self) -> int:
        return self.top_level_tool_calls + self.nested_tool_calls

    @property
    def mcp_top(self) -> int:
        return sum(n for k, n in self.tools_top.items() if k.startswith("mcp__"))

    @property
    def mcp_nested(self) -> int:
        return sum(n for k, n in self.tools_nested.items() if k.startswith("mcp__"))

    @property
    def leaks(self) -> int:
        return len(self.leak_calls)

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
            "mcp_top": self.mcp_top,
            "mcp_nested": self.mcp_nested,
            "leaks": self.leaks,
            "tools_top": dict(sorted(self.tools_top.items())),
            "tools_nested": dict(sorted(self.tools_nested.items())),
            "leak_calls": list(self.leak_calls),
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


def parse_ts(value) -> datetime | None:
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


def _tool_uses(msg: dict) -> list[dict]:
    content = msg.get("content")
    if not isinstance(content, list):
        return []
    return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]


def find_leaks(text: str, patterns: Iterable[str], cwd: str | None) -> list[str]:
    """Leak patterns that occur in text.

    An occurrence of a pattern that is a parent directory of ``cwd`` is ignored
    when the text there continues into ``cwd`` itself (a path inside the
    session's own working directory).
    """
    cwd = cwd or ""

    def in_cwd(rest: str) -> bool:
        if not rest.startswith(cwd):
            return False
        nxt = rest[len(cwd):len(cwd) + 1]
        return not (nxt.isalnum() or nxt in ("_", "-", "."))

    hits = []
    for pat in patterns:
        if not pat:
            continue
        cwd_inside_pat = bool(cwd) and (cwd == pat or cwd.startswith(pat.rstrip("/") + "/"))
        start = 0
        while (i := text.find(pat, start)) >= 0:
            if not (cwd_inside_pat and in_cwd(text[i:])):
                hits.append(pat)
                break
            start = i + 1
    return hits


Stamp = tuple  # (datetime, original string)


def _earlier(cur: Stamp | None, new: Stamp) -> Stamp:
    return new if cur is None or new[0] < cur[0] else cur


def _later(cur: Stamp | None, new: Stamp) -> Stamp:
    return new if cur is None or new[0] > cur[0] else cur


def summarize(
    paths: Iterable[str],
    session_id: str,
    include_sidechains: bool = False,
    leak_patterns: Iterable[str] = DEFAULT_LEAK_PATTERNS,
) -> SessionStats:
    """Summarise one session made of one or more JSONL files."""
    paths = list(paths)
    leak_patterns = list(leak_patterns)
    stats = SessionStats(session_id=session_id, path=paths[0] if paths else "")

    usage_by_msg: dict[str, dict[str, int]] = {}
    anon_turns = 0
    seen_calls: set[str] = set()
    first = last = first_user = last_assistant = None

    for p in paths:
        for rec in iter_records(p):
            if rec.get("isSidechain") and not include_sidechains:
                continue
            raw_ts = rec.get("timestamp")
            ts = parse_ts(raw_ts)
            if ts is not None:
                first = _earlier(first, (ts, raw_ts))
                last = _later(last, (ts, raw_ts))

            rtype = rec.get("type")
            virtual = bool(rec.get("isVirtual"))
            if rtype == "user" and not virtual:
                if ts is not None:
                    first_user = _earlier(first_user, (ts, raw_ts))
                continue
            if rtype != "assistant":
                continue
            msg = rec.get("message")
            if not isinstance(msg, dict):
                continue
            model = msg.get("model")
            if not virtual and model == "<synthetic>":
                continue

            # Tool calls: model-made (top-level) or script-made (nested).
            bucket = stats.tools_nested if virtual else stats.tools_top
            cwd = rec.get("cwd") if isinstance(rec.get("cwd"), str) else None
            for b in _tool_uses(msg):
                cid = b.get("id")
                if isinstance(cid, str) and cid:
                    if cid in seen_calls:
                        continue
                    seen_calls.add(cid)
                name = b.get("name") or "?"
                bucket[name] = bucket.get(name, 0) + 1
                text = json.dumps(b.get("input"), ensure_ascii=False)
                hits = find_leaks(text, leak_patterns, cwd)
                if hits:
                    stats.leak_calls.append(
                        {"tool": name, "nested": virtual, "patterns": hits}
                    )

            if virtual:
                continue

            # Model turn: one real API response.
            if ts is not None:
                last_assistant = _later(last_assistant, (ts, raw_ts))
            if isinstance(model, str) and model and model not in stats.models:
                stats.models.append(model)
            mid = msg.get("id")
            if not (isinstance(mid, str) and mid):
                anon_turns += 1
                mid = f"_anon{anon_turns}"
            slot = usage_by_msg.setdefault(mid, {f: 0 for f in USAGE_FIELDS})
            usage = msg.get("usage")
            if isinstance(usage, dict):
                for f in USAGE_FIELDS:
                    v = usage.get(f)
                    if isinstance(v, int) and v > slot[f]:
                        slot[f] = v

    stats.first_ts = first[1] if first else None
    stats.last_ts = last[1] if last else None
    stats.first_user_ts = first_user[1] if first_user else None
    stats.last_assistant_ts = last_assistant[1] if last_assistant else None
    stats.model_turns = len(usage_by_msg)
    for slot in usage_by_msg.values():
        for f in USAGE_FIELDS:
            setattr(stats, f, getattr(stats, f) + slot[f])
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
    path: str,
    include_sidechains: bool = False,
    leak_patterns: Iterable[str] = DEFAULT_LEAK_PATTERNS,
) -> SessionStats:
    session_id = os.path.splitext(os.path.basename(path))[0]
    paths = [path]
    if include_sidechains:
        paths += subagent_files(path)
    stats = summarize(paths, session_id, include_sidechains, leak_patterns)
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
    ("mcp_top", "mcp_top"),
    ("mcp_nested", "mcp_nested"),
    ("leaks", "leaks"),
    ("input_tokens", "in"),
    ("cache_creation_input_tokens", "cache_w"),
    ("cache_read_input_tokens", "cache_r"),
    ("total_input_tokens", "in_total"),
    ("output_tokens", "out"),
    ("models", "models"),
]
NUMERIC = {"wall_s", "turns", "tools", "top", "nested", "mcp_top", "mcp_nested",
           "leaks", "in", "cache_w", "cache_r", "in_total", "out"}

CSV_COLUMNS = [c for c, _ in TABLE_COLUMNS] + [
    "tools_top", "tools_nested", "leak_tools", "path"
]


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


def _counts(d: dict[str, int], sep: str = ", ") -> str:
    return sep.join(f"{k}={v}" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def _leak_names(s: SessionStats) -> str:
    return ";".join(
        f"{c['tool']}{'(nested)' if c['nested'] else ''}:{'|'.join(c['patterns'])}"
        for c in s.leak_calls
    )


def format_table(rows: list[SessionStats]) -> str:
    use_label = any(r.label for r in rows)
    cols = [c for c in TABLE_COLUMNS if use_label or c[0] != "label"]
    header = [h for _, h in cols]
    body = []
    for r in rows:
        d = r.to_dict()
        body.append([
            _short_ts(d[k]) if k in ("first_ts", "last_ts") else _cell(d[k])
            for k, _ in cols
        ])
    widths = [max([len(header[i])] + [len(b[i]) for b in body]) for i in range(len(header))]

    def fmt(line: list[str]) -> str:
        return "  ".join(
            cell.rjust(widths[i]) if header[i] in NUMERIC else cell.ljust(widths[i])
            for i, cell in enumerate(line)
        ).rstrip()

    out = [fmt(header), fmt(["-" * w for w in widths])] + [fmt(b) for b in body]
    out += ["", "tool calls by name:"]
    for r in rows:
        name = r.label or r.session_id
        out.append(f"  {name}: top: {_counts(r.tools_top) or '(none)'}")
        out.append(f"  {' ' * len(name)}  nested: {_counts(r.tools_nested) or '(none)'}")
        if r.leak_calls:
            out.append(f"  {' ' * len(name)}  leaks: {_leak_names(r)}")
    return "\n".join(out)


def format_csv(rows: list[SessionStats]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for r in rows:
        d = r.to_dict()
        w.writerow([_cell(d[c]) for c, _ in TABLE_COLUMNS] + [
            _counts(r.tools_top, ";"), _counts(r.tools_nested, ";"), _leak_names(r), d["path"]
        ])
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
    p.add_argument("--leak-pattern", action="append", default=None, metavar="TEXT",
                   help="text whose presence in a tool input counts as a leak; repeatable, "
                   "replaces the defaults: " + ", ".join(DEFAULT_LEAK_PATTERNS))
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
    patterns = args.leak_pattern if args.leak_pattern else list(DEFAULT_LEAK_PATTERNS)

    rows = []
    for f in resolve_paths(args.paths, since, args.projects_dir):
        s = summarize_file(f, args.include_sidechains, patterns)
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
