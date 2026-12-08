"""A small Kubernetes question-answering agent for local models.

One tool (read-only kubectl), one loop, no framework. It talks to any
OpenAI-compatible chat endpoint, such as llama.cpp's llama-server.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

READ_ONLY_VERBS = {"get", "describe", "logs", "top", "events", "version", "api-resources", "explain"}
FORBIDDEN = re.compile(r"[;&|<>`$\\\n]")
MAX_TOOL_OUTPUT = 4000

SYSTEM_PROMPT = (
    "You answer questions about a Kubernetes cluster. "
    "You cannot see the cluster directly: call the kubectl tool to look, then answer from what it returned. "
    "Only read-only commands are allowed. Never guess; if you have not checked, check. "
    "Finish with a short answer that names the exact resources involved."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "kubectl",
            "description": (
                "Run one read-only kubectl command and return its output. "
                "Allowed verbs: " + ", ".join(sorted(READ_ONLY_VERBS)) + "."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "args": {
                        "type": "string",
                        "description": "Everything after 'kubectl', for example: get pods -n shop",
                    }
                },
                "required": ["args"],
            },
        },
    }
]


@dataclass
class Trace:
    """What happened during one question."""

    answer: str = ""
    steps: int = 0
    tool_calls: int = 0
    rejected_calls: int = 0      # refused by the allow-list
    malformed_calls: int = 0     # arguments were not valid JSON or had no 'args'
    failed_commands: int = 0     # kubectl ran and returned an error
    truncated_steps: int = 0     # the model hit the token limit before finishing its turn
    reasoning_chars: int = 0     # size of the model's hidden reasoning, in characters
    prompt_tokens: int = 0
    completion_tokens: int = 0
    generation_seconds: float = 0.0
    wall_seconds: float = 0.0
    stopped: str = ""            # "answered", "step_limit" or "error: ..."
    commands: list[str] = field(default_factory=list)


def run_kubectl(args: str, kubeconfig: str) -> tuple[str, str]:
    """Returns (status, output). status is 'ok', 'rejected' or 'failed'."""
    if FORBIDDEN.search(args):
        return "rejected", "Rejected: shell operators are not allowed. Pass plain kubectl arguments."
    try:
        parts = shlex.split(args)
    except ValueError as exc:
        return "rejected", f"Rejected: could not parse arguments ({exc})."
    if parts and parts[0] == "kubectl":
        parts = parts[1:]
    if not parts or parts[0] not in READ_ONLY_VERBS:
        verb = parts[0] if parts else "(nothing)"
        return "rejected", f"Rejected: '{verb}' is not allowed. Use one of: {', '.join(sorted(READ_ONLY_VERBS))}."
    if any(p in ("--kubeconfig", "--context", "-w", "--watch", "-f", "--follow") or p.startswith("--kubeconfig=") for p in parts):
        return "rejected", "Rejected: that flag is not allowed."

    proc = subprocess.run(
        ["kubectl", "--kubeconfig", kubeconfig, "--request-timeout=15s", *parts],
        capture_output=True, text=True, timeout=30,
    )
    output = (proc.stdout if proc.returncode == 0 else proc.stderr or proc.stdout).strip() or "(no output)"
    if len(output) > MAX_TOOL_OUTPUT:
        output = output[:MAX_TOOL_OUTPUT] + "\n... (output truncated)"
    return ("ok" if proc.returncode == 0 else "failed"), output


def chat(base_url: str, messages: list[dict], temperature: float) -> dict:
    payload = {
        "model": "local",
        "messages": messages,
        "tools": TOOLS,
        "temperature": temperature,
        "max_tokens": 1500,
    }
    if os.environ.get("LLM_NO_THINK"):  # Qwen3 reasons before answering unless told not to
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("LLM_API_KEY"):  # needed for a remote server, such as the Colab notebook
        headers["Authorization"] = f"Bearer {os.environ['LLM_API_KEY']}"
    request = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:  # keep the server's explanation, it says what went wrong
        detail = exc.read().decode(errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from None


def ask(question: str, base_url: str, kubeconfig: str, max_steps: int = 8, temperature: float = 0.6) -> Trace:
    trace = Trace()
    started = time.monotonic()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]

    try:
        for _ in range(max_steps):
            reply = chat(base_url, messages, temperature)
            trace.steps += 1
            usage = reply.get("usage", {})
            trace.prompt_tokens += usage.get("prompt_tokens", 0)
            trace.completion_tokens += usage.get("completion_tokens", 0)
            trace.generation_seconds += reply.get("timings", {}).get("predicted_ms", 0.0) / 1000

            message = reply["choices"][0]["message"]
            trace.reasoning_chars += len(message.get("reasoning_content") or "")
            if reply["choices"][0].get("finish_reason") == "length":
                trace.truncated_steps += 1
            calls = message.get("tool_calls") or []
            if not calls:
                text = message.get("content") or ""
                trace.answer = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                trace.stopped = "answered"
                break

            # The reasoning text is not sent back: it only costs context.
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                trace.tool_calls += 1
                try:
                    args = json.loads(call["function"]["arguments"])["args"]
                    if not isinstance(args, str):
                        raise TypeError("args is not a string")
                except (json.JSONDecodeError, KeyError, TypeError):
                    trace.malformed_calls += 1
                    result = 'Invalid call. Pass JSON like {"args": "get pods -n shop"}.'
                else:
                    trace.commands.append(args)
                    status, result = run_kubectl(args, kubeconfig)
                    if status == "rejected":
                        trace.rejected_calls += 1
                    elif status == "failed":
                        trace.failed_commands += 1
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        else:
            trace.stopped = "step_limit"
    except Exception as exc:  # a context overflow or a server error ends the run, and is recorded
        trace.stopped = f"error: {type(exc).__name__}: {str(exc)[:300]}"

    trace.wall_seconds = time.monotonic() - started
    return trace


if __name__ == "__main__":
    import sys

    result = ask(
        " ".join(sys.argv[1:]) or "What is wrong in the shop namespace?",
        base_url=os.environ.get("LLM_URL", "http://127.0.0.1:8081"),
        kubeconfig=os.environ.get("KUBECONFIG", "kubeconfig"),
    )
    for command in result.commands:
        print(f"  $ kubectl {command}")
    print(result.answer or f"[no answer: {result.stopped}]")
