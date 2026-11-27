"""Runs the panel's app.js in Node against a minimal stub DOM (skipped without Node)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[2] / "src" / "oncall_copilot" / "ui" / "web" / "app.js"

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const els = {};
function el(id) {
  if (!els[id]) els[id] = {
    id, hidden: false, disabled: false, open: false, value: "", textContent: "", innerHTML: "",
    className: "", title: "", scrollTop: 0, clientHeight: 0, scrollHeight: 0, offsetWidth: 0,
    listeners: {}, classList: { add() {}, remove() {} },
    addEventListener(type, fn) { this.listeners[type] = fn; },
    replaceChildren() {}, append() {},
  };
  return els[id];
}
const calls = [];
const ctx = {
  document: { getElementById: el, createElement: () => el("tmp" + Math.random()) },
  window: { pywebview: { api: { start_call: (t) => calls.push(t) } } },
  setInterval: () => 0, setTimeout: () => 0, Date, Math, String, Object, JSON,
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx);
const view = JSON.parse(process.argv[3]);
el("ticket-text").value = "TICKET-1 printer offline";
el("ticket").open = true;
el("start").listeners.click();
ctx.window.render(view);
console.log(JSON.stringify({calls, value: el("ticket-text").value, open: el("ticket").open,
                            summary: el("summary").textContent}));
"""

LIVE_VIEW = {
    "mode": "live", "status": {"level": "green", "text": ""}, "timer_s": 0, "say": "",
    "next": {"kind": "", "text": "", "kb": False}, "cue": None, "changed": [],
    "drawer_open": False, "transcript_only": False,
    "drawer": {"alt": [], "troubleshooting": {"likely": "", "steps": [], "done": []},
               "facts": [], "transcript": []},
    "post": {"summary": "", "next_steps": [], "email": "", "ticket_note": "",
             "report_pending": False},
}


def run_app_js(tmp_path, view):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run(["node", str(harness), str(APP_JS), json.dumps(view)],
                         capture_output=True, encoding="utf-8", timeout=30, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_ticket_text_cleared_once_the_call_is_live(tmp_path):
    res = run_app_js(tmp_path, LIVE_VIEW)
    assert res["calls"] == ["TICKET-1 printer offline"]  # this call still gets its ticket
    assert res["value"] == "" and res["open"] is False  # the next call starts blank


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_pending_report_text_is_neutral(tmp_path):
    view = dict(LIVE_VIEW, mode="post_call",
                post=dict(LIVE_VIEW["post"], report_pending=True))
    res = run_app_js(tmp_path, view)
    assert res["summary"] == "Report couldn't be generated — retry."
    assert "unavailable" not in res["summary"]
