"""Runs the panel's app.js in Node against a minimal stub DOM (skipped without Node)."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[2] / "src" / "oncall_copilot" / "ui" / "web" / "app.js"

HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const els = {};
function el(id) {
  if (!els[id]) {
    const e = {
      id, hidden: false, disabled: false, open: false, value: "", textContent: "", innerHTML: "",
      className: "", title: "", scrollTop: 0, clientHeight: 0, scrollHeight: 0, offsetWidth: 0,
      children: [], listeners: {},
      addEventListener(type, fn) { this.listeners[type] = fn; },
      replaceChildren(...kids) { this.children = kids; }, append(...kids) { this.children.push(...kids); },
    };
    const cl = () => e.className.split(/\s+/).filter(Boolean);
    e.classList = {
      add(c) { if (!cl().includes(c)) e.className = cl().concat(c).join(" "); },
      remove(c) { e.className = cl().filter((x) => x !== c).join(" "); },
      contains: (c) => cl().includes(c),
      toggle(c, on) { if (on === undefined) on = !cl().includes(c); on ? this.add(c) : this.remove(c); return on; },
    };
    els[id] = e;
  }
  return els[id];
}
const calls = [], api = {
  start_call: (t) => calls.push(t), answer: () => calls.push("answer"),
  think_deeper: () => calls.push("think_deeper"),
};
const ctx = {
  document: { getElementById: el, createElement: () => el("tmp" + Math.random()) },
  window: { pywebview: { api } },
  setInterval: () => 0, setTimeout: () => 0, Date, Math, String, Object, JSON,
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[2], "utf8"), ctx);
const view = JSON.parse(process.argv[3]);
const click = process.argv[4];
el("ticket-text").value = "TICKET-1 printer offline";
el("ticket").open = true;
el("start").listeners.click();
ctx.window.render(view);
if (click) el(click).listeners.click();
const out = {calls, value: el("ticket-text").value, open: el("ticket").open};
for (const id in els) {
  if (id.startsWith("tmp")) continue;
  const e = els[id];
  out[id] = e.textContent; out[id + ".hidden"] = e.hidden; out[id + ".disabled"] = e.disabled;
  out[id + ".class"] = e.className;
  out[id + ".kids"] = e.children.map((k) => ({cls: k.className, text: k.textContent}));
}
console.log(JSON.stringify(out));
"""

LIVE_VIEW = {
    "mode": "live", "status": {"level": "green", "text": ""}, "timer_s": 0, "say": "",
    "next": {"kind": "", "text": "", "kb": False}, "cue": None, "changed": [],
    "drawer_open": False, "transcript_only": False,
    "drawer": {"alt": [], "troubleshooting": {"likely": "", "steps": [], "done": []},
               "facts": []}, "transcript": [],
    "partials": {"client": "", "engineer": ""}, "speaking": {"client": False, "engineer": False},
    "claude": {"busy": [], "last": None}, "saw": None, "deeper_hint": False, "lag_s": 0.0,
    "guidance": "on",
    "post": {"summary": "", "next_steps": [], "email": "", "ticket_note": "",
             "report_pending": False, "writing": False},
}


def view(**kw):
    return dict(LIVE_VIEW, **kw)


def run_app_js(tmp_path, view, click=""):
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    out = subprocess.run(["node", str(harness), str(APP_JS), json.dumps(view), click],
                         capture_output=True, encoding="utf-8", timeout=30, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def run(v, click=""):
    with tempfile.TemporaryDirectory() as d:
        return run_app_js(Path(d), v, click)


@needs_node
def test_ticket_text_cleared_once_the_call_is_live(tmp_path):
    res = run_app_js(tmp_path, LIVE_VIEW)
    assert res["calls"] == ["TICKET-1 printer offline"]  # this call still gets its ticket
    assert res["value"] == "" and res["open"] is False  # the next call starts blank


@needs_node
def test_pending_report_text_is_neutral(tmp_path):
    view = dict(LIVE_VIEW, mode="post_call",
                post=dict(LIVE_VIEW["post"], report_pending=True))
    res = run_app_js(tmp_path, view)
    assert res["summary"] == "Report couldn't be generated — retry."
    assert "unavailable" not in res["summary"]


def busy(kind, model="haiku", elapsed=1.2):
    return {"busy": [{"kind": kind, "model": model, "elapsed_s": elapsed}], "last": None}


@needs_node
def test_busy_answer_shows_spinner_label_and_disables_button():
    out = run(view(claude=busy("answer")))
    assert out["strip-claude"] == "Asking Claude · Haiku · 1.2s" and out["spin-claude.hidden"] is False
    assert out["answer.disabled"] is True and out["answer"] == "Asking Claude…"
    assert out["say-spin.hidden"] is False


@needs_node
def test_connect_label():
    out = run(view(claude=busy("connect")))
    assert out["strip-claude"] == "Connecting to Claude" and out["answer.disabled"] is True


@needs_node
def test_deep_busy_keeps_answer_enabled():
    out = run(view(claude=busy("deep", "sonnet", 4.0)))
    assert out["strip-claude"] == "Asking Claude · Sonnet · 4.0s"
    assert out["answer.disabled"] is False and out["say-spin.hidden"] is True


@needs_node
def test_answered_and_failed_labels():
    ok = run(view(claude={"busy": [], "last": {"kind": "answer", "ok": True, "wall_s": 1.4}}))
    assert ok["strip-claude"] == "Answered in 1.4 s" and ok["spin-claude.hidden"] is True
    bad = run(view(claude={"busy": [], "last": {"kind": "answer", "ok": False, "wall_s": 9.0}}))
    assert bad["strip-claude"] == "Claude didn't answer"


@needs_node
def test_idle_answer_button_text():
    out = run(view())
    assert out["answer"] == "Answer (Ctrl+Shift+Space)" and out["answer.disabled"] is False
    assert out["spin-claude.hidden"] is True and out["say-spin.hidden"] is True
    assert out["strip-claude"] == ""


@needs_node
def test_transcript_rows_and_partials():
    lines = [{"speaker": "client", "text": "hello", "sent": True},
             {"speaker": "engineer", "text": "hi", "sent": False}]
    out = run(view(transcript=lines, partials={"client": "still talk", "engineer": ""}))
    assert [k["cls"] for k in out["transcript.kids"]] == ["line client sent", "line engineer unsent"]
    assert out["partial-client"] == "still talk" and out["partial-client.hidden"] is False
    assert out["partial-engineer.hidden"] is True


@needs_node
def test_lag_label():
    assert run(view(lag_s=3.4))["strip-stt"] == "Transcription behind by 3 s"
    assert run(view(lag_s=0))["strip-stt"] == "Transcribing live"


@needs_node
def test_saw_panel():
    saw = {"text": "C: hi", "model": "haiku", "input_tokens": 3402, "cached_tokens": 3000,
           "output_tokens": 180, "wall_s": 1.4}
    out = run(view(saw=saw))
    assert out["saw-text"] == "C: hi"
    for part in ("Haiku", "3402 in", "3000 cached", "180 out", "1.4 s"):
        assert part in out["saw-meta"]


SAW_NOTE = "+ system prompt (profile, playbooks), cached"


@needs_node
def test_saw_footer_notes_the_cached_system_prompt():
    saw = {"kind": "answer", "text": "C: hi", "model": "haiku", "input_tokens": 3402,
           "cached_tokens": 3000, "output_tokens": 180, "wall_s": 1.4}
    assert run(view(saw=saw))["saw-meta"].endswith(SAW_NOTE)


@needs_node
def test_saw_footer_shows_ellipsis_while_its_call_is_in_flight():
    saw = {"kind": "answer", "text": "C: hi\n[HELP]", "model": "haiku", "input_tokens": 0,
           "cached_tokens": 0, "output_tokens": 0, "wall_s": 0.0}
    out = run(view(saw=saw, claude=busy("answer")))
    assert "…" in out["saw-meta"] and "0 in" not in out["saw-meta"]
    assert "Haiku" in out["saw-meta"] and out["saw-meta"].endswith(SAW_NOTE)
    # usage not reported yet (e.g. the end event has not arrived): still no fake zeros
    assert "0 in" not in run(view(saw=saw))["saw-meta"]


@needs_node
def test_saw_footer_says_no_reply_when_the_call_failed():
    saw = {"kind": "answer", "text": "C: hi", "model": "haiku", "input_tokens": 0,
           "cached_tokens": 0, "output_tokens": 0, "wall_s": 0.0}
    meta = run(view(saw=saw))["saw-meta"]  # ended, nothing busy, no usage
    assert "No reply" in meta and "…" not in meta and "0 in" not in meta


@needs_node
def test_deeper_hint_visible():
    on = run(view(deeper_hint=True))
    assert on["deeper-hint"] == "Claude suggests: Think deeper" and on["deeper-hint.hidden"] is False
    assert run(view())["deeper-hint.hidden"] is True
    assert run(view(deeper_hint=True), "deeper-hint")["calls"][-1] == "think_deeper"


@needs_node
def test_meters_follow_speaking():
    out = run(view(speaking={"client": True, "engineer": False}))
    assert "on" in out["meter-client.class"].split()
    assert "on" not in out["meter-engineer.class"].split()


@needs_node
def test_answer_and_deeper_click_call_api():
    assert run(view(), "answer")["calls"][-1] == "answer"
    assert run(view(), "deeper")["calls"][-1] == "think_deeper"


@needs_node
def test_post_writing_spinner():
    post = dict(LIVE_VIEW["post"], writing=True)
    assert run(view(mode="post_call", post=post))["post-spin.hidden"] is False
    assert run(view(mode="post_call"))["post-spin.hidden"] is True


@needs_node
def test_answer_disabled_when_guidance_off_or_paused():
    off = run(view(guidance="off", transcript_only=True))
    assert off["answer"] == "Guidance off" and off["answer.disabled"] is True
    paused = run(view(guidance="paused"))
    assert paused["answer"] == "Guidance paused" and paused["answer.disabled"] is True
    on = run(view(guidance="on"))
    assert on["answer"] == "Answer (Ctrl+Shift+Space)" and on["answer.disabled"] is False
