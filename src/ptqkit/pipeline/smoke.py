"""Sanity test of a served checkpoint: a few requests to an OpenAI-compatible endpoint, each with a known answer.

A quantized checkpoint can pass every offline check and still be served wrong (a wrong flag, a loader that reads
a scale the wrong way). These catch the usual symptoms: garbage after the first token, no stop, broken tool calls.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any, NamedTuple

from ptqkit.errors import UsageError

DEFAULT_TIMEOUT_SECONDS = 600
_MAX_TOKENS = 4096
_PREVIEW = 60  # characters of a reply shown in a result
_ERROR_PREVIEW = 200

Verdict = tuple[bool, str]  # (passed, what was seen)
Judge = Callable[[Mapping[str, Any], Any], Verdict]


class Case(NamedTuple):
    """One request with a known answer."""

    name: str
    # the body of the chat completion, without the model and sampling settings
    request: dict[str, Any]
    judge: Judge  # (the reply's message, its finish_reason) -> verdict


_READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file from the repository",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


def _judge_math(message: Mapping[str, Any], finish: Any) -> Verdict:
    text = message.get("content") or ""
    return finish == "stop" and "391" in text, f"finish={finish} content={text[:_PREVIEW]!r}"


def _judge_tool_call(message: Mapping[str, Any], finish: Any) -> Verdict:
    calls = [
        (call["function"]["name"], call["function"]["arguments"])
        for call in message.get("tool_calls") or []
    ]
    passed = finish == "tool_calls" and len(calls) == 1 and calls[0][0] == "read_file"
    try:
        passed = passed and json.loads(calls[0][1]).get("path", "").endswith("main.py")
    except (ValueError, IndexError, AttributeError):
        passed = False
    return passed, f"finish={finish} tool_calls={calls}"


def _judge_echo(message: Mapping[str, Any], finish: Any) -> Verdict:
    text = (message.get("content") or "").strip()
    passed = finish == "stop" and text == "alpha beta gamma delta"
    return passed, f"finish={finish} content={text[:_PREVIEW]!r}"


def _ask(content: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": content}]}


CASES = (
    Case("math", _ask("What is 17*23? Answer with just the number."), _judge_math),
    Case(
        "tool",
        {**_ask("Open src/main.py so we can fix the bug in it."), "tools": [_READ_FILE_TOOL]},
        _judge_tool_call,
    ),
    Case("echo", _ask("Repeat exactly, with nothing else: alpha beta gamma delta"), _judge_echo),
)


def _complete(url: str, body: Mapping[str, Any], timeout: int) -> dict[str, Any]:
    """POST one chat completion and return its first choice."""
    request = urllib.request.Request(  # noqa: S310
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    # run() has checked the scheme: http or https only.
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        choice: dict[str, Any] = json.load(response)["choices"][0]
    return choice


def run(
    url: str, model: str, effort: str | None = None, timeout: int = DEFAULT_TIMEOUT_SECONDS
) -> dict[str, Any]:
    """Send every case to the endpoint at `url`, which serves `model`.

    effort: chat_template_kwargs.reasoning_effort, for models that take it.
    Returns {"ok": all passed, "cases": [{"name", "ok", "seconds", "detail"}, ...]}. A case whose request
    fails counts as failed; nothing is raised for an endpoint that is down.
    """
    if not url.startswith(("http://", "https://")):
        raise UsageError(f"--url must start with http:// or https://, got {url}")
    results = []
    for case in CASES:
        body = dict(case.request, model=model, max_tokens=_MAX_TOKENS, temperature=0)
        if effort:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        started = time.time()
        try:
            choice = _complete(url, body, timeout)
            passed, detail = case.judge(choice["message"], choice.get("finish_reason"))
        except urllib.error.HTTPError as error:
            passed, detail = False, f"HTTP {error.code}: {error.read()[:_ERROR_PREVIEW]!r}"
        except (urllib.error.URLError, OSError, KeyError, ValueError) as error:
            passed, detail = False, f"{type(error).__name__}: {error}"
        results.append(
            {
                "name": case.name,
                "ok": passed,
                "seconds": round(time.time() - started, 1),
                "detail": detail,
            }
        )
    return {"ok": all(result["ok"] for result in results), "cases": results}
