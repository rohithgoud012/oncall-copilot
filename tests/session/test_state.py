from oncall_copilot.brain.schemas import DeepReply, LiveReply, NextAction
from oncall_copilot.session.models import CaseState


def test_merge_live_dedupes_facts():
    s = CaseState(facts=["prod only"])
    s.merge_live(LiveReply(chg=1, facts=["Prod only", "since Monday", "since monday"], type="troubleshooting"))
    assert s.facts == ["prod only", "since Monday"] and s.call_type == "troubleshooting"


def test_merge_live_chg0_still_merges_facts_and_keeps_type():
    s = CaseState(call_type="status_check")
    s.merge_live(LiveReply(chg=0, facts=["a"]))
    assert s.facts == ["a"] and s.call_type == "status_check"


def test_merge_live_next_ask_goes_to_open_questions_and_alt():
    s = CaseState()
    s.merge_live(LiveReply(chg=1, next=NextAction(kind="ask", text="When did it start?", src="general"),
                           alt=["Every user?"]))
    assert "When did it start?" in s.open_questions and "Every user?" in s.open_questions
    s.mark_asked("when did it start?")
    assert "When did it start?" not in s.open_questions and s.asked == ["when did it start?"]
    s.mark_asked("When did it start?")
    assert len(s.asked) == 1


def test_merge_live_does_not_reopen_asked():
    s = CaseState(asked=["Every user?"])
    s.merge_live(LiveReply(chg=1, alt=["every user?"]))
    assert s.open_questions == []


def test_merge_deep_replaces_hypotheses():
    s = CaseState(hypotheses=[{"text": "old"}], steps_done=["x"])
    s.merge_deep(DeepReply(hypotheses=[{"text": "new", "likelihood": "high", "evidence": "e", "src": "general"}],
                           next_steps=["restart"], ruled_out=["dns"]))
    assert [h["text"] for h in s.hypotheses] == ["new"]
    assert s.steps_done == ["x"]


def test_merge_deep_keeps_next_steps_and_ruled_out_out_of_facts():
    s = CaseState(facts=["prod only"])
    s.merge_deep(DeepReply(hypotheses=[{"text": "stale cache"}],
                           next_steps=[f"step {i}" for i in range(5)],
                           ruled_out=["dns", "licence"]))
    assert s.facts == ["prod only"]  # ruled-out items are not facts
    assert s.ruled_out == ["dns", "licence"]
    assert s.next_steps == ["step 0", "step 1", "step 2"]  # capped
    s.merge_deep(DeepReply(hypotheses=[], next_steps=["only this"], ruled_out=["proxy"] + ["dns"]))
    assert s.next_steps == ["only this"]  # latest analysis replaces the steps
    assert s.ruled_out == ["dns", "licence", "proxy"]  # accumulated, deduped


def test_ruled_out_capped():
    s = CaseState()
    for i in range(12):
        s.merge_deep(DeepReply(ruled_out=[f"cause {i}"]))
    assert len(s.ruled_out) == 8 and s.ruled_out[-1] == "cause 11"


def test_open_questions_capped_to_newest_five():
    s = CaseState()
    for i in range(10):
        s.merge_live(LiveReply(chg=1, next=NextAction(kind="ask", text=f"question {i}?"),
                               alt=[f"alt {i}?"]))
    assert len(s.open_questions) == 5
    assert s.open_questions[-1] == "alt 9?" and "question 0?" not in s.open_questions
