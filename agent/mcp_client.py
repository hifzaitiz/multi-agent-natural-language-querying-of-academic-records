"""
How agents call the MCP server.

If MCP_URL is set (e.g. http://127.0.0.1:8001/mcp) the agent talks to a
running server over HTTP, which is the real deployment. Otherwise it loads the
server in-process; the calls still go through the MCP protocol and the same
safety checks, but no separate process has to be started first. Experiments
use the in-process form so they cannot fail because a server was not running.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.exceptions import ToolError

ROOT = Path(__file__).resolve().parent.parent


def _target():
    url = os.environ.get("MCP_URL")
    if url:
        return url
    sys.path.insert(0, str(ROOT / "server"))
    from mcp_server import mcp
    return mcp


async def call(tool: str, args: dict | None = None):
    """Call one MCP tool. Raises ToolError with the server's message on refusal."""
    async with Client(_target()) as c:
        result = await c.call_tool(tool, args or {})
        return result.data


__all__ = ["call", "ToolError"]
