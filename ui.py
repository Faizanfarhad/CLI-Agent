# ui.py
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

console = Console()

DEFAULT_HINT = "figure out by yourself"
DETAIL_LIMIT = 2000

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _clean(text: str) -> str:
    """Strip ANSI escapes so untrusted output cannot control the terminal."""
    return _ANSI_ESCAPE.sub("", str(text))


def _report_body(
    message: str, detail: str | None, hint: str | None
) -> Text:
    body = Text()
    body.append(_clean(message), style="bold")
    if detail:
        detail_text = _clean(detail).strip()
        if len(detail_text) > DETAIL_LIMIT:
            detail_text = detail_text[:DETAIL_LIMIT] + "\n… [truncated]"
        body.append("\n\n")
        body.append(detail_text, style="dim")
    if hint is None:
        hint = DEFAULT_HINT
    if hint:
        body.append("\n\n")
        body.append(f"hint: {_clean(hint)}", style="italic dim")
    return body


def _render(renderable: Any, fallback: str) -> None:
    """Never let a rendering failure hide the error itself."""
    try:
        console.print(renderable)
    except Exception:
        try:
            print(fallback)
        except Exception:
            pass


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


@dataclass
class ApprovalRequest:
    tool: str
    arguments: dict[str, Any]
    preview: str | None = None
    destructive: bool = False


def _approval_text(request: ApprovalRequest) -> str:
    if request.preview:
        return _clean(request.preview)
    return _clean(
        json.dumps(request.arguments, ensure_ascii=False, indent=2, default=str)
    )


def _read_approval() -> bool:
    """Ask for typed approval; fail closed when nobody can answer."""
    is_tty = getattr(sys.stdin, "isatty", lambda: False)
    if not is_tty():
        try:
            print("Approval requires an interactive terminal; cancelled.")
        except Exception:
            pass
        return False
    try:
        answer = input("Type 'yes' to execute; anything else cancels: ")
    except (EOFError, KeyboardInterrupt):
        try:
            print()
        except Exception:
            pass
        return False
    return answer.strip().casefold() == "yes"


class PlainUI:
    """Fallback that behaves like the current print statements."""

    def tool_call(self, call: ToolCall) -> None:
        print(f"\ntool '{call.name}' called\n")

    def tool_result(self, result: ToolResult) -> None:
        print(f"\n'tool call result : {result.output}' \n")

    def error(
        self,
        message: str,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        print(f"\nError: {_clean(message)}")
        if detail:
            print(_clean(detail))
        print(f"hint: {_clean(hint or DEFAULT_HINT)}")

    def warning(
        self,
        message: str,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        print(f"\nWarning: {_clean(message)}")
        if detail:
            print(_clean(detail))
        print(f"hint: {_clean(hint or DEFAULT_HINT)}")

    def confirm(self, request: ApprovalRequest) -> bool:
        print(f"\nApproval required: {_clean(request.tool)}")
        print(_approval_text(request))
        if request.destructive:
            print("⚠ this action can destroy data")
        return _read_approval()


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
                    f"{result.name}{'' if result.ok else ' failed'} "
                    f"· {result.elapsed:.1f}s"
                ),
                border_style="green" if result.ok else "red",
            )
        )

    def error(
        self,
        message: str,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        _render(
            Panel(
                _report_body(message, detail, hint),
                title="error",
                border_style="red",
            ),
            f"Error: {_clean(message)}",
        )

    def warning(
        self,
        message: str,
        detail: str | None = None,
        hint: str | None = None,
    ) -> None:
        _render(
            Panel(
                _report_body(message, detail, hint),
                title="warning",
                border_style="yellow",
            ),
            f"Warning: {_clean(message)}",
        )

    def confirm(self, request: ApprovalRequest) -> bool:
        body = Text(_approval_text(request))
        if request.destructive:
            body.append("\n\n")
            body.append("⚠ this action can destroy data", style="bold red")
        _render(
            Panel(
                body,
                title=f"approval required · {_clean(request.tool)}",
                border_style="red" if request.destructive else "yellow",
            ),
            f"Approval required: {_clean(request.tool)}\n"
            f"{_approval_text(request)}",
        )
        return _read_approval()


ui = RichUI()