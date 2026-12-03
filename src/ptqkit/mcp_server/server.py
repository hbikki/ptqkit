"""The MCP server on stdio. It is a child process of the agent's client and opens no network port.

Start it with `ptq mcp` (needs the `mcp` extra: pip install 'ptqkit[mcp]').
"""

from __future__ import annotations

from ptqkit.errors import UsageError
from ptqkit.mcp_server.runs import run_start, run_status
from ptqkit.mcp_server.tools import doctor, list_models, report, smoke

TOOLS = (list_models, doctor, report, run_start, run_status, smoke)


def main() -> None:
    """Serve the tools over MCP on stdin/stdout until the client closes the connection."""
    try:
        try:
            from mcp.server.mcpserver import MCPServer  # mcp 2.x
        except ImportError:
            # mcp 1.x: the same class under its old name
            from mcp.server.fastmcp import FastMCP as MCPServer
    except ImportError as error:
        raise UsageError(
            f"the MCP server needs the 'mcp' package: pip install 'ptqkit[mcp]' ({error})"
        ) from None
    server = MCPServer("ptqkit")
    for tool in TOOLS:
        server.tool()(tool)
    server.run(transport="stdio")
