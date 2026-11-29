"""Synchronous bridge from the agent loop to the Playwright MCP server.

The agent uses synchronous Ollama calls, but the MCP Python SDK is async.
The Client/stdio context managers use anyio task groups, so they must be
entered and exited in the same task. A long-lived task owns the client and
serves requests from a thread-safe queue.
"""

from __future__ import annotations

import atexit
import queue
import threading
from concurrent.futures import Future
from typing import Any

import anyio
from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters
from mcp.types import ImageContent, TextContent

PLAYWRIGHT_PARAMS = StdioServerParameters(
    command="npx",
    args=[
        "-y", "@playwright/mcp@latest",
        "--headless",
        "--disable-gpu",
        "--disable-dev-shm-usage",
        "--isolated",
        "--no-sandbox",
        "--image-responses", "omit",
    ],
)


class MCPBridge:
    def __init__(self, params: StdioServerParameters, timeout: float = 30.0):
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        self._requests: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None
        self._tools: list[Any] = []
        self._timeout = timeout
        self._closed = False
        self._task = self._portal.start_task_soon(self._serve, params)

    async def _serve(self, params: StdioServerParameters) -> None:
        try:
            async with Client(params) as client:
                listed = await client.list_tools()
                self._tools = listed.tools
                self._ready.set()

                while True:
                    request = await anyio.to_thread.run_sync(self._requests.get)
                    if request is None:
                        return

                    name, arguments, future = request
                    try:
                        result = await client.call_tool(name, arguments)
                    except BaseException as error:
                        future.set_exception(error)
                    else:
                        future.set_result(result)
        except BaseException as error:
            self._startup_error = error
            self._ready.set()
            raise

    def _wait_ready(self) -> None:
        if not self._ready.wait(self._timeout):
            raise TimeoutError("MCP server did not start")
        if self._startup_error is not None:
            raise RuntimeError("MCP server failed to start") from self._startup_error

    def list_tools(self) -> list[Any]:
        self._wait_ready()
        return self._tools

    def call_tool(self, name: str, arguments: dict[str, Any]):
        self._wait_ready()
        future: Future = Future()
        self._requests.put((name, arguments, future))
        return future.result(timeout=120)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ready.is_set() and self._startup_error is None:
            self._requests.put(None)
        try:
            self._task.result(timeout=10)
        except Exception:
            pass
        self._portal_cm.__exit__(None, None, None)


_bridge: MCPBridge | None = None


def get_bridge() -> MCPBridge:
    global _bridge
    if _bridge is None:
        _bridge = MCPBridge(PLAYWRIGHT_PARAMS)
        atexit.register(_bridge.close)
    return _bridge


def close_bridge() -> None:
    global _bridge
    if _bridge is not None:
        _bridge.close()
        _bridge = None


def result_text(result) -> str:
    parts: list[str] = []
    for block in result.content:
        if isinstance(block, TextContent):
            parts.append(block.text)
        elif isinstance(block, ImageContent):
            parts.append(f"[image omitted: {block.mime_type}]")
        else:
            parts.append(str(block))

    text = "\n".join(parts).strip() or "(no output)"
    if result.is_error:
        return f"Browser action failed: {text}"
    return text


_BROWSER_ACTIONS = {
    "navigate": "browser_navigate",
    "snapshot": "browser_snapshot",
    "click": "browser_click",
    "type": "browser_type",
    "press_key": "browser_press_key",
    "close": "browser_close",
}


def browser_tool() -> dict:
    return {
        "type": "function",
        "function": {
            "name": "browser",
            "description": (
                "Control a headless Playwright browser. Use 'navigate' with a URL, "
                "then 'snapshot' to read the page and get element refs, then "
                "'click' or 'type' with a target ref such as 'e13'. "
                "Use 'press_key' for keys like Enter. Call 'close' when finished."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(_BROWSER_ACTIONS),
                    },
                    "url": {
                        "type": "string",
                        "description": "URL for navigate.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Element ref from browser_snapshot, e.g. e13.",
                    },
                    "text": {
                        "type": "string",
                        "description": "Text for type.",
                    },
                    "key": {
                        "type": "string",
                        "description": "Key for press_key, e.g. Enter.",
                    },
                },
                "required": ["action"],
            },
        },
    }


def run_browser(
    action: str,
    url: str | None = None,
    target: str | None = None,
    text: str | None = None,
    key: str | None = None,
) -> str:
    mcp_name = _BROWSER_ACTIONS.get(action)
    if mcp_name is None:
        raise ValueError(f"Unknown browser action: {action}")

    if action == "navigate":
        if not url:
            raise ValueError("navigate requires url")
        arguments = {"url": url}
    elif action == "click":
        if not target:
            raise ValueError("click requires target")
        arguments = {"target": target}
    elif action == "type":
        if not target or text is None:
            raise ValueError("type requires target and text")
        arguments = {"target": target, "text": text}
    elif action == "press_key":
        if not key:
            raise ValueError("press_key requires key")
        arguments = {"key": key}
    else:
        arguments = {}

    return result_text(get_bridge().call_tool(mcp_name, arguments))


if __name__ == "__main__":
    try:
        print(run_browser("navigate", url="https://example.com")[:600])
        print(run_browser("snapshot")[:1200])
        print(run_browser("close"))
    finally:
        close_bridge()
