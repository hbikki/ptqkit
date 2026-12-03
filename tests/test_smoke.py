"""The serving smoke test, against a local stub of an OpenAI-compatible endpoint."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ptqkit.errors import UsageError
from ptqkit.pipeline import smoke


def _serve(reply):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            data = json.dumps(reply(body)).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)  # loopback only, any free port
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _good(body):
    text = body["messages"][0]["content"]
    if "tools" in body:
        msg = {
            "content": "",
            "tool_calls": [
                {"function": {"name": "read_file", "arguments": '{"path": "src/main.py"}'}}
            ],
        }
        return {"choices": [{"message": msg, "finish_reason": "tool_calls"}]}
    answer = "391" if "17*23" in text else "alpha beta gamma delta"
    return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}


def test_smoke_passes_a_healthy_endpoint_and_fails_a_broken_one():
    srv, url = _serve(_good)
    res = smoke.run(url, "m", effort="high", timeout=10)
    assert res["ok"]
    assert [c["name"] for c in res["cases"]] == ["math", "tool", "echo"]
    srv.shutdown()
    # what a checkpoint served with the wrong quantization flag looks like: text, but never the right
    # text or a stop
    srv, url = _serve(
        lambda body: {
            "choices": [{"message": {"content": "the the the"}, "finish_reason": "length"}]
        }
    )
    res = smoke.run(url, "m", timeout=10)
    assert not res["ok"]
    assert not any(c["ok"] for c in res["cases"])
    assert "finish=length" in res["cases"][0]["detail"]
    srv.shutdown()
    assert not smoke.run("http://127.0.0.1:1", "m", timeout=2)["ok"]  # nothing listening
    with pytest.raises(UsageError, match="http"):
        smoke.run("file:///etc/hosts", "m")
