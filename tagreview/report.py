"""What a demo 2 run printed and recorded: scripts and tool calls as they happen, then counts and cost."""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import AsyncIterable
from decimal import Decimal
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.messages import (
    AgentStreamEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelResponse,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.usage import RunUsage

RUN_CODE = 'run_code'
BAR = '─' * 78


def short(value: Any, limit: int = 110) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = ' '.join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + '…'


class Printer:
    """Event stream handler: prints each script as the model sends it, each direct tool call, and script results."""

    def __init__(self, out: Any = sys.stdout) -> None:
        self.out = out
        self.scripts = 0

    def _print(self, text: str) -> None:
        print(text, file=self.out, flush=True)

    def call(self, part: ToolCallPart) -> None:
        if part.tool_name != RUN_CODE:
            self._print(f'→ {part.tool_name}({short(part.args_as_dict(), 100)})')
            return
        self.scripts += 1
        code = part.args_as_dict().get('code', '').rstrip()
        self._print('\n'.join([f'\n┌ script {self.scripts} {BAR[:68]}', *(f'│ {line}' for line in code.splitlines()), f'└{BAR}']))

    async def __call__(self, ctx: RunContext[Any], events: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in events:
            if isinstance(event, FunctionToolCallEvent):
                self.call(event.part)
            elif isinstance(event, FunctionToolResultEvent) and event.part.tool_name == RUN_CODE:
                self._print(f'  ← {short(event.part.model_response_str(), 160)}')


def count_tool_calls(messages: list[ModelMessage]) -> dict[str, Any]:
    """Direct tool calls the model made, and the nested ones its scripts made, by tool name."""
    direct: Counter[str] = Counter()
    nested: Counter[str] = Counter()
    for message in messages:
        for part in message.parts:
            if isinstance(message, ModelResponse) and isinstance(part, ToolCallPart):
                direct[part.tool_name] += 1
            elif isinstance(part, ToolReturnPart) and part.tool_name == RUN_CODE and isinstance(part.metadata, dict):
                nested.update(str(getattr(call, 'tool_name', '?')) for call in (part.metadata.get('tool_calls') or {}).values())
    return {'direct': dict(direct), 'nested': dict(nested), 'direct_total': direct.total(), 'nested_total': nested.total()}


def scripts(messages: list[ModelMessage]) -> list[str]:
    return [part.args_as_dict().get('code', '') for m in messages if isinstance(m, ModelResponse)
            for part in m.parts if isinstance(part, ToolCallPart) and part.tool_name == RUN_CODE]


def agent_cost(usage: RunUsage, messages: list[ModelMessage]) -> Decimal | None:
    """The run's cost in USD as Pydantic AI priced it (genai-prices); else priced response by response; else None."""
    if usage.cost is not None:
        return usage.cost
    total = Decimal(0)
    for m in messages:
        if isinstance(m, ModelResponse):
            try:
                total += m.cost().total_price
            except LookupError:
                return None
    return total or None


def usd(value: Decimal | float | None) -> str:
    """'$0.051', or '$0.00023' below a cent; 'n/a' when unknown."""
    if value is None:
        return 'n/a'
    return f'${value:.3f}' if value >= Decimal('0.01') else f'${value:.5f}'
