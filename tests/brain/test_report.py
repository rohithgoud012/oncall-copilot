import json
from pathlib import Path

from oncall_copilot.brain.claude_cli import CallResult
from oncall_copilot.brain.report import (
    ReportGenerator,
    compact_transcript,
    generate_and_save,
    render_markdown,
    retry_pending,
)
from oncall_copilot.brain.schemas import Report
from oncall_copilot.config import load_settings
from oncall_copilot.session.models import CaseState, Segment
from oncall_copilot.session.store import CallStore

from .conftest import read_jsonl

ROOT = Path(__file__).resolve().parents[2]
SYSTEM = "report system prompt"
REPORT = {
    "summary": "Client reports login failures since Monday. Cache cleared, login works.",
    "call_type": "troubleshooting",
    "issue_in_client_words": "Nobody can log in since Monday",
    "timeline": ["Asked for error text", "Cleared session cache"],
    "root_cause": {"status": "suspected", "text": "Stale session cache", "evidence": "Cleared, login ok"},
    "status": "resolved",
    "next_steps": [{"text": "Confirm login with two users", "owner": "client", "due": "today"}],
    "open_questions": ["Did the Monday update touch SSO?"],
    "client_email": "Hi, thanks for your patience. Login should work now.",
    "ticket_note": "Cleared session cache; login verified by client.",
    "coaching": {"went_well": ["Asked for error text early"], "try_next": ["Check recent deploys first"]},
}


class RecordingCli:
    """Stands in for ClaudeCli and records each prompt it is sent."""

    def __init__(self, text=None, ok=True):
        self.text, self.ok = text or json.dumps(REPORT), ok
        self.prompts: list[str] = []
        self.calls: list[dict] = []

    def one_shot(self, prompt, *, system, stage, purpose, retries=1):
        self.prompts.append(prompt)
        self.calls.append({"system": system, "stage": stage, "purpose": purpose, "retries": retries})
        if not self.ok:
            return CallResult(False, None, "network", "boom")
        return CallResult(True, self.text, None, None)


def _seg(speaker, text, t=0.0):
    return Segment(speaker, t, t + 1.0, text)


def _settings():
    return load_settings(ROOT)


def _call(store, segments, state=None, ticket=""):
    cs = store.new_call(ticket)
    for s in segments:
        store.append_segment(cs, s)
    if state is not None:
        cs.state = state
        store.save_state(cs)
    return cs


def test_compact_merges_same_speaker_and_strips_fillers():
    segs = [_seg("client", "um it fails"), _seg("client", "since uh monday"), _seg("engineer", "Got it.")]
    assert compact_transcript(segs) == "C: it fails since monday\nE: Got it."


def test_compact_strips_whole_word_fillers_only_and_keeps_unicode():
    segs = [_seg("client", "so, um, the café invoice is €5, you know?"),
            _seg("engineer", "Unhappy likely umbrella “quoted” text")]
    out = compact_transcript(segs)
    assert out == ("C: so, the café invoice is €5?\n"
                   "E: Unhappy likely umbrella “quoted” text")


def test_compact_drops_lines_that_are_only_fillers():
    segs = [_seg("client", "uh"), _seg("engineer", "Hello"), _seg("client", "um, ah")]
    assert compact_transcript(segs) == "E: Hello"


def test_report_uses_sonnet_medium_and_single_call(tmp_path, set_mode, make_cli, argv_log):
    set_mode("json:" + json.dumps(REPORT))
    gen = ReportGenerator(make_cli(), _settings(), SYSTEM)
    cs = _call(CallStore(tmp_path), [_seg("client", "it fails")])
    r = gen.generate(cs)
    assert isinstance(r, Report)
    assert r.root_cause.text == "Stale session cache"
    calls = [e for e in read_jsonl(argv_log) if "-p" in e["argv"]]
    assert len(calls) == 1
    argv = calls[0]["argv"]
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--effort") + 1] == "medium"


def test_report_input_excludes_guidance_history(tmp_path):
    store = CallStore(tmp_path)
    state = CaseState(call_type="troubleshooting", facts=["Error 503 on checkout"],
                      hypotheses=[{"text": "Load balancer drain"}],
                      steps_done=["Restarted the worker"],
                      open_questions=["Which region?"],
                      asked=["GUIDANCE-HISTORY-ASKED-QUESTION"])
    cs = _call(store, [_seg("client", "um checkout is down"), _seg("engineer", "Which region?")],
               state=state, ticket="Acme, ticket 4411")
    cli = RecordingCli()
    ReportGenerator(cli, _settings(), SYSTEM).generate(cs)
    prompt = cli.prompts[0]
    assert "Acme, ticket 4411" in prompt
    assert "C: checkout is down" in prompt
    assert "Error 503 on checkout" in prompt
    assert "Restarted the worker" in prompt
    assert "Load balancer drain" in prompt
    assert "Which region?" in prompt
    assert "GUIDANCE-HISTORY-ASKED-QUESTION" not in prompt
    assert cli.calls[0]["purpose"] == "report"
    assert cli.calls[0]["retries"] == 0
    assert cli.calls[0]["system"] == SYSTEM


def test_render_has_sections():
    md = render_markdown(Report.model_validate(REPORT))
    for heading in ("## Summary", "## Issue", "## Timeline", "## Root cause", "## Next steps",
                    "## Open questions", "## Client email", "## Ticket note", "## Coaching",
                    "## Status"):
        assert heading in md, heading
    assert "Confirm login with two users" in md
    assert "client" in md and "today" in md
    assert "Check recent deploys first" in md


def test_failure_marks_pending_and_retry_succeeds(tmp_path, set_mode, make_cli):
    store = CallStore(tmp_path)
    cs = _call(store, [_seg("client", "login broken")], ticket="Acme")
    gen = ReportGenerator(make_cli(), _settings(), SYSTEM)

    set_mode("limit")
    assert generate_and_save(gen, cs, store) is None
    assert store.pending_reports() == [cs.call_id]

    set_mode("json:" + json.dumps(REPORT))
    assert retry_pending(store, gen) == 1
    assert store.pending_reports() == []
    assert "Stale session cache" in (store.call_dir(cs.call_id) / "report.md").read_text(encoding="utf-8")
    saved = json.loads((store.call_dir(cs.call_id) / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "resolved"


def test_unparseable_reply_is_treated_as_failure(tmp_path, set_mode, make_cli):
    store = CallStore(tmp_path)
    cs = _call(store, [_seg("client", "login broken")])
    set_mode("json:not a report at all")
    assert ReportGenerator(make_cli(), _settings(), SYSTEM).generate(cs) is None
    assert generate_and_save(ReportGenerator(make_cli(), _settings(), SYSTEM), cs, store) is None
    assert store.pending_reports() == [cs.call_id]


def test_retry_pending_counts_only_successes(tmp_path):
    store = CallStore(tmp_path)
    a = _call(store, [_seg("client", "one")])
    b = _call(store, [_seg("client", "two")])
    store.mark_report_pending(a.call_id)
    store.mark_report_pending(b.call_id)
    cli = RecordingCli(ok=False)
    assert retry_pending(store, ReportGenerator(cli, _settings(), SYSTEM)) == 0
    assert set(store.pending_reports()) == {a.call_id, b.call_id}
    assert len(cli.prompts) == 2


def test_report_input_has_ruled_out_and_capped_open_questions_but_no_deep_suggestions(tmp_path):
    store = CallStore(tmp_path)
    state = CaseState(facts=["Error 503"], ruled_out=["DNS outage"],
                      next_steps=["DEEP-SUGGESTED-STEP"],
                      open_questions=[f"Question {i}?" for i in range(9)])
    cs = _call(store, [_seg("client", "checkout is down")], state=state)
    cli = RecordingCli()
    ReportGenerator(cli, _settings(), SYSTEM).generate(cs)
    prompt = cli.prompts[0]
    assert "ruled out: DNS outage" in prompt
    assert "DEEP-SUGGESTED-STEP" not in prompt  # guidance, not a call fact
    assert "Question 8?" in prompt and "Question 3?" not in prompt  # newest five only


def test_report_retries_stop_after_three_failures(tmp_path):
    store = CallStore(tmp_path)
    cs = _call(store, [_seg("client", "one")])
    store.mark_report_pending(cs.call_id)
    cli = RecordingCli(ok=False)
    gen = ReportGenerator(cli, _settings(), SYSTEM)
    for _ in range(5):
        retry_pending(store, gen)
    assert len(cli.prompts) == 3 and store.pending_reports() == []


def test_empty_call_gets_stub_report_without_claude(tmp_path):
    from oncall_copilot.brain.report import save_empty_call_report
    store = CallStore(tmp_path)
    cs = _call(store, [], ticket="INC-1")
    store.mark_report_pending(cs.call_id)
    r = save_empty_call_report(cs, store)
    assert r.summary == "No speech was captured on this call." and r.client_email == ""
    assert store.pending_reports() == []
    assert "No speech was captured" in (store.call_dir(cs.call_id) / "report.md").read_text(
        encoding="utf-8")
    cli = RecordingCli()
    assert generate_and_save(ReportGenerator(cli, _settings(), SYSTEM), cs, store).summary == r.summary
    assert cli.prompts == []  # never a Sonnet call for an empty call
