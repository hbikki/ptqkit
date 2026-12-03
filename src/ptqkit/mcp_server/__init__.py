"""The ptq operations as MCP tools, so an agent can plan, run, check and report a quantization.

tools    list_models, doctor, report, smoke: answer directly
runs     run_start, run_status: a run takes hours, so it runs in the background
server   main(): serve the tools over MCP on stdin and stdout
"""

from ptqkit.mcp_server.runs import run_start, run_status
from ptqkit.mcp_server.server import TOOLS, main
from ptqkit.mcp_server.tools import doctor, list_models, report, smoke

__all__ = ["TOOLS", "doctor", "list_models", "main", "report", "run_start", "run_status", "smoke"]
