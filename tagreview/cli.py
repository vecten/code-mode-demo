"""tagreview: run the demo 2 tag review once and report what it did.

  uv run --env-file .env tagreview a                   # run A, the scheduled review (code mode)
  uv run --env-file .env tagreview a --no-code-mode    # the same, with plain tool calling
  uv run --env-file .env tagreview b                   # run B, the ad hoc question
  uv run --env-file .env tagreview "<any prompt>"

Prints each script as the model sends it, each direct tool call, the answer, the proposals the run queued, usage and
cost (the agent's, from genai-prices via Pydantic AI, plus the decision model's). Writes a run record (no tool
results) to runs/demo2/. Needs ANTHROPIC_API_KEY and TYPESAFE_API_KEY.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic_ai.usage import UsageLimits

from tagreview import config, report, tools
from tagreview.agent import DEFAULT_MODEL, Deps, build_agent
from tagreview.prompts import PROMPTS

REQUEST_LIMIT = 300


async def run(prompt: str, *, model: Any = DEFAULT_MODEL, code_mode: bool = True, queue_path: Path | None = None,
              out: Any = sys.stdout, record_dir: Path | None = config.RUNS_DIR) -> dict[str, Any]:
    prompt = PROMPTS.get(prompt, prompt)
    started = datetime.now(timezone.utc)
    run_id = started.strftime('%Y%m%dT%H%M%S') + ('-cm' if code_mode else '-tc')
    deps = Deps(run_id=run_id, queue_path=Path(queue_path or config.QUEUE_PATH))
    model_name = model if isinstance(model, str) else getattr(model, 'model_name', type(model).__name__)
    print(f'tagreview · {"code mode" if code_mode else "tool calling"} · {model_name} · run {run_id}\n> {prompt}', file=out, flush=True)

    jev = tools.jev.reset_spend()
    t0 = time.perf_counter()
    result = await build_agent(model, code_mode).run(
        prompt, deps=deps, event_stream_handler=report.Printer(out), usage_limits=UsageLimits(request_limit=REQUEST_LIMIT))
    wall = time.perf_counter() - t0

    messages, usage = result.all_messages(), result.usage
    calls = report.count_tool_calls(messages)
    cost = report.agent_cost(usage, messages)
    jev_cost = jev.cost if jev.priced == jev.calls else None
    proposals = tools.read_queue(run_id, deps.queue_path)
    record = {
        'run_id': run_id, 'prompt': prompt, 'mode': 'code_mode' if code_mode else 'tool_calling', 'model': model_name,
        'started_at': started.isoformat(timespec='seconds'), 'wall_s': round(wall, 1),
        'requests': usage.requests, 'tool_calls': calls,
        'input_tokens': usage.input_tokens, 'cache_read_tokens': usage.cache_read_tokens,
        'cache_write_tokens': usage.cache_write_tokens, 'output_tokens': usage.output_tokens,
        'agent_cost_usd': None if cost is None else float(cost), 'jev_calls': jev.calls,
        'jev_cost_usd': None if jev_cost is None else float(jev_cost),
        'scripts': report.scripts(messages), 'output': result.output,
        'proposals': [{k: p[k] for k in ('company_id', 'current_tag', 'new_tag', 'evidence')} for p in proposals],
    }

    print(f'\n{result.output}\n', file=out)
    if proposals:
        print(f'Queued for review ({len(proposals)}):', file=out)
        for p in proposals:
            print(f'  {p["company_id"]:<24} {p["current_tag"]} → {p["new_tag"]}', file=out)
    nested = f' + {calls["nested_total"]} inside {len(record["scripts"])} script(s)' if code_mode else ''
    print(f'\nwall {wall:.1f}s · model requests {usage.requests} · tool calls {calls["direct_total"]}{nested}\n'
          f'input tokens {usage.input_tokens:,} (cache read {usage.cache_read_tokens:,}) · output tokens {usage.output_tokens:,}\n'
          f'cost: agent {report.usd(cost)} + decision model {report.usd(jev_cost)} ({jev.calls} calls)', file=out, flush=True)

    if record_dir is not None:
        record_dir.mkdir(parents=True, exist_ok=True)
        (record_dir / f'{run_id}.json').write_text(json.dumps(record, indent=1, ensure_ascii=False) + '\n')
    return record


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog='tagreview', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('prompt', help='"a" (run A), "b" (run B) or a prompt of your own')
    ap.add_argument('--no-code-mode', action='store_true', help='plain tool calling: no CodeMode capability')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    args = ap.parse_args(argv)
    asyncio.run(run(args.prompt, model=args.model, code_mode=not args.no_code_mode))


if __name__ == '__main__':
    main()
