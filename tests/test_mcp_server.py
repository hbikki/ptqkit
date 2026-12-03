"""The MCP server: its tools called directly, then over stdio."""

import asyncio
import json
import os
import sys
import time

import pytest

from ptqkit import mcp_server
from ptqkit.errors import UsageError
from ptqkit.mcp_server import runs


def test_mcp_tools(tiny_ergo, tmp_path):
    models = mcp_server.list_models()
    assert set(models) == {"glm5", "ergo"}
    assert models["glm5"]["recipes"]["derived"]["needs"] == {
        "base": "uncalibrated",
        "scales": "mixed",
    }
    assert set(mcp_server.doctor()) == {"hardware", "notes"}  # no source: the machine only
    d = mcp_server.doctor(src=tiny_ergo, recipes=["mxfp4"], work=str(tmp_path / "w"))
    assert d["fits"]
    assert d["engine"] == "weight_only"
    assert "CPUs" in d["hardware"]
    assert d["groups"] == {"experts": {"names": 4, "missing": 0, "example": None, "error": None}}
    assert d["recipes"] == ["mxfp4"]
    assert d["config_errors"] == []
    assert "device cpu" in d["plan"]
    json.dumps(d)  # what a tool returns must be JSON
    with pytest.raises(UsageError, match="no run was started"):
        mcp_server.run_status(str(tmp_path / "nothing"))
    work, out = str(tmp_path / "work"), str(tmp_path / "out")
    started = mcp_server.run_start(tiny_ergo, out, ["mxfp4"], work)
    assert started["started"]
    assert started["pid"] > 0
    for _ in range(120):
        status = mcp_server.run_status(work)
        if not status["running"]:
            break
        time.sleep(0.5)
    assert not status["running"]
    assert (status["exit_code"], status["failed"]) == (0, False), status["log_tail"]
    assert status["finished_locally"] == ["mxfp4"]
    assert os.path.isfile(os.path.join(out, "mxfp4", "provenance.json"))
    runs._children.clear()  # as a restarted server sees it: the pid is gone, the log tells the outcome
    again = mcp_server.run_status(work)
    assert not again["running"]
    assert again["exit_code"] is None
    assert not again["failed"]
    rep = mcp_server.report(tiny_ergo, os.path.join(out, "mxfp4"), "mxfp4")
    assert rep["ok"]
    assert rep["totals"]["quantized"] == {"mxfp4": 4}
    assert "## By group" in rep["markdown"]


def test_mcp_over_stdio():
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    async def go():
        params = mcp.StdioServerParameters(command=sys.executable, args=["-m", "ptqkit", "mcp"])
        async with stdio_client(params) as (r, w), mcp.ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            res = await s.call_tool("list_models", {})
            return tools, res.content[0].text

    tools, text = asyncio.run(asyncio.wait_for(go(), 60))
    assert tools == {"list_models", "doctor", "report", "run_start", "run_status", "smoke"}
    assert "Amazon Ergo" in text
