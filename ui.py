# ui.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

console = Console()


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: str
    elapsed: float


class PlainUI:
    """Fallback that behaves like the current print statements."""

    def tool_call(self, call: ToolCall) -> None:
        print(f"\ntool '{call.name}' called\n")

    def tool_result(self, result: ToolResult) -> None:
        print(f"\n'tool call result : {result.output}' \n")

    def error(self, message: str, detail: str | None = None) -> None:
        print(f"\nError: {message}\n")


class RichUI(PlainUI):
    def tool_call(self, call: ToolCall) -> None:
        body = json.dumps(
            call.arguments, ensure_ascii=False, indent=2, default=str
        )
        if len(body) > 800:
            body = body[:800] + "\n… [truncated]"
        console.print(
            Panel(
                Syntax(body, "json", word_wrap=True),
                title=f"⚙ {call.name}",
                border_style="yellow",
            )
        )

    def tool_result(self, result: ToolResult) -> None:
        output = result.output
        if len(output) > 2000:
            output = output[:2000] + "\n… [truncated]"
        console.print(
            Panel(
                Text(output),
                title=(
                    f"{'✓' if result.ok else '✗'} "
                    f"{result.name} · {result.elapsed:.1f}s"
                ),
                border_style="green" if result.ok else "red",
            )
        )

    def error(self, message: str, detail: str | None = None) -> None:
        console.print(
            Panel(detail or message, title="error", border_style="red")
        )


ui = RichUI()