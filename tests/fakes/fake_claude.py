"""Fake `claude` CLI for tests. Run as [sys.executable, fake_claude.py].

Env: FAKE_CLAUDE_ARGV_LOG (jsonl of {"argv", "cwd"}), FAKE_CLAUDE_AUTH (ok|logged_out|api_key),
FAKE_CLAUDE_MODE (echo | json:<payload> | limit | auth | sleep:<s> | garbage).
Stream-json mode (`--input-format stream-json`) loops over `respond`; `die_after:<n>` exits after n results.
"""
import json
import os
import sys
import time

USAGE = {"input_tokens": 11, "output_tokens": 7, "cache_read_input_tokens": 5,
         "cache_creation_input_tokens": 3}
MODEL_USAGE = {"fake-haiku-1": {"thinkingTokens": 4}}


def envelope(result, is_error=False):
    return {"type": "result", "result": result, "is_error": is_error, "usage": USAGE,
            "modelUsage": MODEL_USAGE, "duration_ms": 12, "total_cost_usd": 0.0}


def respond(mode, prompt):
    """-> (stdout_text, exit_code) for one message in the given mode."""
    if mode.startswith("sleep:"):
        time.sleep(float(mode.split(":", 1)[1]))
        return json.dumps(envelope("slept")), 0
    if mode == "garbage":
        return "this is not json {{{", 0
    if mode == "limit":
        return json.dumps(envelope("Claude usage limit reached. Resets 5pm", True)), 1
    if mode == "auth":
        return json.dumps(envelope("Not logged in · Please run /login", True)), 1
    if mode.startswith("json:"):
        return json.dumps(envelope(mode.split(":", 1)[1])), 0
    return json.dumps(envelope(prompt)), 0  # echo


def out(text):
    sys.stdout.buffer.write(text.encode("utf-8"))
    sys.stdout.buffer.flush()


def run_stream(mode):
    """stream-json: one JSON user line in -> one result line out. `die_after:<n>` exits after n results."""
    die_after = int(mode.split(":", 1)[1]) if mode.startswith("die_after:") else None
    if die_after is not None:
        mode = "echo"
    done = 0
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        content = json.loads(raw.decode("utf-8"))["message"]["content"]
        text, _ = respond(mode, content)
        out(text + "\n")
        done += 1
        if die_after is not None and done >= die_after:
            return 0
    return 0


def run_print(mode):
    prompt = sys.stdin.buffer.read().decode("utf-8")
    text, code = respond(mode, prompt)
    out(text + "\n")
    return code


def main(argv):
    path = os.environ.get("FAKE_CLAUDE_ARGV_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"argv": argv, "cwd": os.getcwd()}) + "\n")
    if "--version" in argv:
        out("2.1.295 (Claude Code)\n")
        return 0
    if argv[:2] == ["auth", "status"]:
        kind = os.environ.get("FAKE_CLAUDE_AUTH", "ok")
        body = {"ok": {"loggedIn": True, "authMethod": "claude.ai", "subscriptionType": "pro"},
                "logged_out": {"loggedIn": False},
                "api_key": {"loggedIn": True, "authMethod": "api_key"}}[kind]
        out(json.dumps(body) + "\n")
        return 0
    if "-p" in argv and "--input-format" in argv:
        return run_stream(os.environ.get("FAKE_CLAUDE_MODE", "echo"))
    if "-p" in argv:
        return run_print(os.environ.get("FAKE_CLAUDE_MODE", "echo"))
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
