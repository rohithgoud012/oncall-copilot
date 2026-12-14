import re
import shutil
from pathlib import Path

import yaml

from oncall_copilot.brain.prompts import (
    build_deep_prompt,
    build_live_system,
    build_seed_message,
    build_turn_message,
)
from oncall_copilot.kb.base import Snippet
from oncall_copilot.session.models import CaseState, Segment

REPO = Path(__file__).resolve().parents[2]
ENGINEER_NAME = "Test Engineer"


def seg(sp, text, t=0.0):
    return Segment(sp, t, t + 1, text)


def make_root(tmp_path):
    for d in ("prompts", "playbooks", "config"):
        shutil.copytree(REPO / d, tmp_path / d)
    p = tmp_path / "config" / "engineer.yaml"
    prof = yaml.safe_load(p.read_text(encoding="utf-8"))
    prof["name"] = ENGINEER_NAME
    p.write_text(yaml.safe_dump(prof), encoding="utf-8")
    return tmp_path


def test_live_system_is_byte_identical_and_static(tmp_path):
    root = make_root(tmp_path)
    a, b = build_live_system(root), build_live_system(root)
    assert a == b and not re.search(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}", a)
    assert "chg" in a and "needs_deeper" in a and ENGINEER_NAME in a
    assert "{engineer_profile}" not in a and "{playbooks}" not in a and "{schema}" not in a


def test_live_system_shipped_root_builds():
    s = build_live_system(REPO)
    assert '{"chg":0}' in s and "kb:<id>" in s


def test_turn_message_only_new_lines():
    m = build_turn_message([seg("client", "It fails"), seg("engineer", "Ok")], [], forced=True)
    assert m.splitlines()[:2] == ["C: It fails", "E: Ok"] and m.endswith("[HELP]")


def test_turn_message_snippets_and_ticket():
    sn = Snippet("a#1", "a", "s", "do the thing", 2.0)
    m = build_turn_message([seg("client", "hi")], [sn], ticket_context="T-1 sync broken")
    lines = m.splitlines()
    assert lines[0] == "[TICKET] T-1 sync broken"
    assert "C: hi" in lines and "[KB a#1] do the thing" in lines
    assert "[HELP]" not in m


def big():
    st = CaseState(call_type="troubleshooting",
                   facts=["fact number %d is long enough" % i * 3 for i in range(40)],
                   steps_done=["step %d" % i * 4 for i in range(30)],
                   open_questions=["question %d" % i * 4 for i in range(30)],
                   hypotheses=[{"text": "h" * 80, "likelihood": "high"}] * 10)
    return st


def test_seed_message_bounded():
    segs = [seg("client", "word " * 60) for _ in range(30)]
    assert len(build_seed_message(big(), segs)) <= 1500
    assert len(build_seed_message(CaseState(), [])) <= 1500


def test_seed_contains_recent_tail():
    m = build_seed_message(CaseState(facts=["prod down"]), [seg("client", "first"), seg("engineer", "last one")])
    assert "prod down" in m and "E: last one" in m


def test_deep_prompt_has_state_lines_and_snippets():
    sn = Snippet("a#1", "a", "s", "kb text", 1.0)
    p = build_deep_prompt(CaseState(facts=["f1"]), [seg("client", "broken")], [sn])
    assert "f1" in p and "C: broken" in p and "[KB a#1] kb text" in p


def test_report_system_fills_profile_and_is_static(tmp_path):
    from oncall_copilot.brain.prompts import build_report_system
    root = make_root(tmp_path)
    a = build_report_system(root)
    assert a == build_report_system(root)
    assert ENGINEER_NAME in a and "{engineer_profile}" not in a
    assert "client_email" in a


def test_seed_keeps_hypotheses_newest_facts_and_ticket():
    st = CaseState(call_type="troubleshooting",
                   facts=[f"fact {i:02d} about the sync" for i in range(30)],
                   hypotheses=[{"text": "Expired service token"}, {"text": "Proxy blocks port"}],
                   open_questions=[f"open question {i}?" for i in range(5)],
                   next_steps=["Rotate the token"], ruled_out=["DNS"])
    segs = [seg("client", "word " * 30) for _ in range(6)] + [seg("engineer", "LAST LINE")]
    m = build_seed_message(st, segs, ticket="INC-4242 nightly sync to SAP fails " + "x" * 600)
    assert len(m) <= 1500
    assert "Expired service token" in m and "Proxy blocks port" in m
    assert "fact 29 about the sync" in m  # newest fact survives
    assert "INC-4242" in m and "x" * 400 not in m  # ticket kept, but capped
    assert "open question 4?" in m and "Rotate the token" in m and "DNS" in m
    assert "E: LAST LINE" in m
    # hypotheses come before facts
    assert m.index("Expired service token") < m.index("fact 29")


def test_seed_bounded_with_everything_full():
    st = big()
    st.next_steps = ["n" * 160] * 3
    st.ruled_out = ["r" * 160] * 8
    st.asked = ["a" * 90] * 30
    segs = [seg("client", "word " * 60) for _ in range(30)]
    m = build_seed_message(st, segs, ticket="t" * 3000)
    assert len(m) <= 1500 and "h" * 80 in m


def test_turn_message_carries_deep_line():
    m = build_turn_message([seg("client", "hi")], [], deep="[DEEP] likely: x; next: y")
    assert m.splitlines() == ["C: hi", "[DEEP] likely: x; next: y"]


def test_noc_stack_reaches_live_and_deep_prompts_without_secrets(tmp_path):
    from oncall_copilot.brain.prompts import build_deep_system
    root = make_root(tmp_path)
    live, deep = build_live_system(root), build_deep_system(root)
    for text in (live, deep):
        assert "Device Sessions" in text and "{stack}" not in text
        assert "172.16.118" not in text and "Ssquid" not in text
    assert '"tech"' in live


def test_deep_system_without_stack_file_still_builds(tmp_path):
    from oncall_copilot.brain.prompts import build_deep_system
    root = make_root(tmp_path)
    (root / "playbooks" / "noc_stack.md").unlink()
    assert "{stack}" not in build_deep_system(root)
