import json
import threading
from pathlib import Path

from oncall_copilot.brain.claude_cli import CallResult
from oncall_copilot.brain.gates import TurnGate
from oncall_copilot.brain.health import HealthStatus, Level
from oncall_copilot.brain.live import PAUSED_MESSAGE, LiveGuide
from oncall_copilot.config import load_settings
from oncall_copilot.kb.base import Snippet
from oncall_copilot.session.models import CaseState, Segment

ROOT = Path(__file__).resolve().parents[2]
CHG0 = '{"chg":0}'


def chg1(**kw):
    d = {"chg": 1, "say": "Could you share the error text?",
         "next": {"kind": "ask", "text": "Get the exact error", "src": "general"}}
    d.update(kw)
    return json.dumps(d)


class FakeLiveSession:
    def __init__(self, env):
        self.env = env
        self.turns = 0
        self.alive = True
        self.closed = False
        self.sent: list[str] = []

    def start(self):
        pass

    def send(self, text):
        self.sent.append(text)
        self.turns += 1
        self.env.all_sent.append(text)
        if self.env.gate_event is not None:
            self.env.entered.set()
            self.env.gate_event.wait(5)
        if self.env.fail_next > 0:
            self.env.fail_next -= 1
            return CallResult(False, None, "other", "boom")
        if self.env.fail:
            return CallResult(False, None, "other", "boom")
        reply = self.env.replies.pop(0) if self.env.replies else CHG0
        return CallResult(True, reply, None, None)

    def close(self):
        self.closed = True
        self.alive = False


class FakeKb:
    def __init__(self, snips=()):
        self.snips, self.queries = list(snips), []

    def search(self, query, k=3):
        self.queries.append(query)
        return list(self.snips)[:k]


class Env:
    def __init__(self, snips=(), auth=None, auto_answer=True):
        self.sessions: list[FakeLiveSession] = []
        self.all_sent: list[str] = []
        self.replies: list[str] = []
        self.fail = False
        self.fail_next = 0
        self.gate_event = None
        self.entered = threading.Event()
        self.updates, self.statuses, self.results = [], [], []
        self.deeper = 0
        self.kb = FakeKb(snips)
        self.state = CaseState()
        self.t = 0.0
        self.activity = []
        s = load_settings(ROOT)
        s.gates.auto_answer = auto_answer
        self.guide = LiveGuide(
            self._factory, TurnGate(), self.kb, self.state, s,
            self.updates.append, self.statuses.append,
            lambda: setattr(self, "deeper", self.deeper + 1), self.results.append,
            auth_check=auth, on_activity=self.activity.append)

    def _factory(self):
        s = FakeLiveSession(self)
        self.sessions.append(s)
        return s

    def say(self, text, speaker="client", gap=10.0):
        """Add a segment, tick well past quiet+gap, and wait for the worker."""
        self.t += gap
        self.guide.on_segment(Segment(speaker, self.t - 1, self.t, text))
        self.guide.tick(self.t + 2, False, False)
        assert self.guide.wait_idle()


LONG = "The checkout page keeps throwing errors since this morning"


def test_prewarm_sends_ticket_context_and_expects_chg0():
    env = Env()
    assert env.guide.begin("Ticket 42: export fails") is True
    first = env.sessions[0].sent[0]
    assert "[TICKET] Ticket 42: export fails" in first
    assert '{"chg":0}' in first
    assert env.updates == []


def test_prewarm_failure_returns_false_and_pauses():
    env = Env()
    env.fail = True
    assert env.guide.begin("t") is False
    assert env.statuses[-1].paused is True


def test_backchannel_does_not_send():
    env = Env()
    env.say("okay")
    assert env.all_sent == []


def test_turn_sends_only_new_segments():
    env = Env()
    env.say(LONG + " alpha")
    env.say("We deployed a new release yesterday evening beta")
    assert len(env.all_sent) == 2
    assert "alpha" in env.all_sent[0]
    assert "alpha" not in env.all_sent[1] and "beta" in env.all_sent[1]
    assert env.all_sent[1].startswith("C: ")


def test_chg0_emits_no_update_but_merges_facts():
    env = Env()
    env.replies = ['{"chg":0,"facts":["build 4.2"]}']
    env.say(LONG)
    assert env.updates == []
    assert env.state.facts == ["build 4.2"]


def test_update_has_kb_flag_when_src_kb():
    env = Env()
    env.replies = [chg1(next={"kind": "do", "text": "Restart the job", "src": "kb:runbook#1"}),
                   chg1()]
    env.say(LONG)
    env.say(LONG + " again and again")
    assert [u.kb for u in env.updates] == [True, False]
    assert env.updates[0].say and env.updates[0].next.text == "Restart the job"


def test_kb_snippet_not_resent():
    snip = Snippet("k1", "doc", "sec", "UNIQUE-SNIPPET-BODY " + "x" * 900, 1.0)
    env = Env(snips=[snip])
    env.say(LONG)
    env.say(LONG + " second one")
    assert "[KB k1]" in env.all_sent[0] and "UNIQUE-SNIPPET-BODY" in env.all_sent[0]
    assert "[KB k1]" not in env.all_sent[1]
    assert len(env.all_sent[0]) < 1000  # snippet clipped to 600
    assert "checkout" in env.kb.queries[0]


def test_one_request_in_flight():
    env = Env()
    env.gate_event = threading.Event()
    env.guide.on_segment(Segment("client", 9, 10, LONG))
    env.guide.tick(20, False, False)
    assert env.entered.wait(5)
    env.guide.on_segment(Segment("client", 29, 30, LONG + " more"))
    env.guide.tick(40, False, False)
    env.gate_event.set()
    assert env.guide.wait_idle()
    assert len(env.all_sent) == 1


def test_rotation_after_25_turns_seeds_state():
    env = Env()
    env.state.facts.append("customer is on v4")
    for i in range(26):
        env.say(f"{LONG} number {i}")
    assert len(env.sessions) == 2
    assert env.sessions[0].turns == 25
    assert env.sessions[1].sent[0].startswith("[RESUME]")
    assert "customer is on v4" in env.sessions[1].sent[0]
    assert "number 25" in env.sessions[1].sent[0]
    assert env.sessions[0].closed


def test_long_call_input_bounded():
    env = Env()
    for i in range(60):
        env.say(f"{LONG} number {i} " + "word " * 200)
    assert len(env.sessions) == 3
    assert max(len(m) for m in env.all_sent) <= 4000


def test_failure_retry_then_respawn_then_pause():
    env = Env()
    env.say(LONG)
    env.fail = True
    env.say(LONG + " again please")
    assert len(env.sessions) == 2  # respawned once
    assert len(env.all_sent) == 1 + 3  # first ok, then try, retry, respawn
    assert env.statuses[-1].paused is True
    assert env.statuses[-1].message == PAUSED_MESSAGE
    env.say(LONG + " third")  # paused: no further sends
    assert len(env.all_sent) == 4


def test_failure_recovers_on_retry():
    env = Env()
    env.say(LONG)
    env.fail_next = 1
    env.replies = [chg1()]
    env.say(LONG + " again please")
    assert len(env.sessions) == 1 and len(env.updates) == 1 and env.statuses == []


def test_resume_after_recheck():
    env = Env(auth=lambda: HealthStatus(Level.GREEN, "ok"))
    env.fail = True
    env.say(LONG)
    assert env.guide.paused
    assert env.guide.recheck() is False  # still failing
    env.fail = False
    assert env.guide.recheck() is True
    assert env.statuses[-1].paused is False
    env.say(LONG + " after resume")
    assert env.all_sent[-1].startswith("C: ")  # normal turn on the new session


def test_recheck_blocked_by_red_auth():
    env = Env(auth=lambda: HealthStatus(Level.RED, "Not signed in"))
    env.fail = True
    env.say(LONG)
    env.fail = False
    n = len(env.all_sent)
    assert env.guide.recheck() is False
    assert len(env.all_sent) == n and env.guide.paused


def test_needs_deeper_calls_callback():
    env = Env()
    env.replies = ['{"chg":0,"needs_deeper":true}']
    env.say(LONG)
    assert env.deeper == 1


def test_bad_reply_is_no_change():
    env = Env()
    env.replies = ["garbage", '{"chg":1,"say":"cut off']
    env.say(LONG)
    env.say(LONG + " and more")
    assert env.updates == [] and env.statuses == []
    env.say(LONG + " still going")
    assert len(env.all_sent) == 3


def test_end_drops_late_result():
    env = Env()
    env.gate_event = threading.Event()
    env.replies = [chg1()]
    env.guide.on_segment(Segment("client", 9, 10, LONG))
    env.guide.tick(20, False, False)
    assert env.entered.wait(5)
    env.guide.end()
    env.gate_event.set()
    env.guide._worker.join(5)
    assert env.updates == [] and env.statuses == []
    assert env.sessions[0].closed
    assert env.guide.generation == 1


def make_env(auto_answer=False, slow_send=False):
    env = Env(auto_answer=auto_answer)
    if slow_send:
        env.gate_event = threading.Event()
    return env


def test_auto_answer_off_never_fires_on_tick():
    env = make_env(auto_answer=False)
    env.guide.begin("t")
    env.guide.on_segment(Segment("client", 0, 1, "my sync is broken since this morning?"))
    for t in range(20):
        env.guide.tick(100.0 + t, False, False)
    env.guide.wait_idle()
    assert len(env.all_sent) == 1 and '{"chg":0}' in env.all_sent[0]


def test_answer_sends_unsent_finals_and_partial_snapshot():
    env = make_env()
    env.guide.on_segment(Segment("client", 0, 1, "There is a red icon"))
    env.guide.on_segment(Segment("engineer", 1, 2, "Okay let me check"))
    assert env.guide.answer_now({"client": "and it says sync", "engineer": ""}) is True
    env.guide.wait_idle()
    msg = env.all_sent[-1]
    assert "C: There is a red icon\nE: Okay let me check\nC: and it says sync (still speaking)" in msg
    assert msg.rstrip().endswith("[HELP]")


def test_second_answer_sends_only_new_lines_and_no_old_partial():
    env = make_env()
    env.guide.on_segment(Segment("client", 0, 1, "There is a red icon"))
    env.guide.answer_now({"client": "and it says sync"})
    env.guide.wait_idle()
    env.guide.on_segment(Segment("engineer", 1, 2, "Try signing out"))
    assert env.guide.answer_now({}) is True
    env.guide.wait_idle()
    msg = env.all_sent[-1]
    assert "E: Try signing out" in msg
    assert "red icon" not in msg and "says sync" not in msg  # partial was never history


def test_answer_with_nothing_new_sends_only_help():
    env = make_env()
    env.guide.begin("t")
    env.guide.answer_now({})
    env.guide.wait_idle()
    assert env.all_sent[-1].strip() == "[HELP]"


def test_answer_ignored_while_busy():
    env = make_env(slow_send=True)
    assert env.guide.answer_now({}) is True
    assert env.guide.busy and env.guide.answer_now({}) is False
    env.gate_event.set()
    env.guide.wait_idle()
    assert not env.guide.busy and len(env.all_sent) == 1


def test_answer_ignored_when_paused_or_ended():
    env = make_env()
    env.fail = True
    env.guide.begin("t")
    assert env.guide.paused and env.guide.answer_now({}) is False
    env2 = make_env()
    env2.guide.end()
    assert env2.guide.answer_now({}) is False


def test_activity_events_for_connect_and_answer():
    env = make_env()
    env.guide.begin("t")
    env.guide.answer_now({})
    env.guide.wait_idle()
    assert [(a.kind, a.phase) for a in env.activity] == [
        ("connect", "start"), ("connect", "end"), ("answer", "start"), ("answer", "end")]
    start = env.activity[2]
    assert start.model == "haiku" and start.sent == env.all_sent[-1]
    assert env.activity[3].ok and env.activity[3].usage is not None


def test_failed_answer_ends_with_ok_false_once():
    env = make_env()
    env.guide.begin("t")
    env.fail = True
    env.guide.answer_now({})
    env.guide.wait_idle()
    assert [(a.kind, a.phase, a.ok) for a in env.activity][-1] == ("answer", "end", False)
    assert sum(a.phase == "end" and a.kind == "answer" for a in env.activity) == 1
    assert sum(a.phase == "start" and a.kind == "answer" for a in env.activity) == 1


def test_end_mid_turn_still_closes_the_activity():
    env = make_env(slow_send=True)
    env.guide.answer_now({})
    assert env.entered.wait(5)
    env.guide.end()
    env.gate_event.set()
    env.guide._worker.join(5)
    assert [(a.phase) for a in env.activity if a.kind == "answer"] == ["start", "end"]
    assert env.updates == []


def test_note_deep_rides_on_next_turn_only_and_never_triggers_one():
    from oncall_copilot.brain.schemas import DeepReply
    env = Env()
    env.say(LONG)
    env.guide.note_deep(DeepReply(
        hypotheses=[{"text": "Expired service token " + "z" * 200}],
        next_steps=["Rotate the token in the admin console"], ruled_out=["DNS"]))
    env.guide.tick(env.t + 30, False, False)  # nothing new from the call: no turn
    assert env.guide.wait_idle() and len(env.all_sent) == 1
    env.say("We also changed the firewall rules on Friday afternoon")
    deep = [ln for ln in env.all_sent[1].splitlines() if ln.startswith("[DEEP]")]
    assert len(deep) == 1 and len(deep[0]) <= 200
    assert deep[0].startswith("[DEEP] likely: Expired service token")
    assert "next: Rotate the token" in deep[0] or len(deep[0]) == 200
    env.say(LONG + " and once more")
    assert "[DEEP]" not in env.all_sent[2]  # sent once


def test_rotation_seed_includes_ticket():
    env = Env()
    env.guide.begin("INC-777 printers offline")
    for i in range(26):
        env.say(f"{LONG} number {i}")
    resume = [m for m in env.all_sent if m.startswith("[RESUME]")]
    assert resume and "INC-777" in resume[0]


def test_long_turn_keeps_help_marker_and_still_speaking():
    """A long Answer turn is cut by dropping whole parts, never by slicing [HELP] off."""
    from oncall_copilot.brain.live import _BODY_MAX
    snips = [Snippet(f"s{i}", "doc", "sec", chr(ord("a") + i) * 600, 1.0 - i / 10) for i in range(3)]
    partials = [Segment("client", 5, 6, "p" * 418), Segment("engineer", 5, 6, "q" * 418)]
    lines = [Segment("client", 0, 4, "l" * 400)]
    deep = "[DEEP] " + "d" * 193
    body = LiveGuide._body(lines, snips, True, deep, partials)
    assert len(body) <= _BODY_MAX
    assert body.rstrip().endswith("[HELP]")
    assert body.count(" (still speaking)") == 2
    assert "[KB s0]" in body and "[KB s2]" not in body  # lowest-ranked snippets go first
    assert deep in body and "l" * 400 in body


def test_oversized_deep_line_is_shortened_not_help():
    from oncall_copilot.brain.live import _BODY_MAX
    partials = [Segment("client", 5, 6, "p" * 400)]
    body = LiveGuide._body([Segment("client", 0, 4, "hello")], [], True, "[DEEP] " + "d" * 5000,
                           partials)
    assert len(body) <= _BODY_MAX
    assert body.rstrip().endswith("[HELP]")
    assert "p" * 400 + " (still speaking)" in body and "[DEEP] ddd" in body


def test_line_texts_shortened_last_and_suffix_kept(monkeypatch):
    import oncall_copilot.brain.live as live_mod
    monkeypatch.setattr(live_mod, "_BODY_MAX", 300)
    body = LiveGuide._body([Segment("client", 0, 1, "a" * 400), Segment("client", 1, 2, "b" * 400)],
                           [], True, "", [Segment("engineer", 1, 2, "c" * 400)])
    assert len(body) <= 300
    assert "aaaa" not in body  # the oldest line went first
    assert body.rstrip().endswith(" (still speaking)\n[HELP]")
