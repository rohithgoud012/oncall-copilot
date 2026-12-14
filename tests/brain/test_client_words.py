"""Words meant for the client: never cut mid-word, never a promise or a time."""
import json
from pathlib import Path

import pytest

from oncall_copilot.brain.schemas import Report, parse_live_reply, parse_model


def live(**fields):
    return parse_live_reply(json.dumps({"chg": 1, **fields}))


def test_slightly_long_text_is_kept_whole():
    nxt = ("Is the sync client still signed in with your old password, or have you not re-entered "
           "the new one yet?")
    cue = "Client is frustrated and asking for a manager; stay calm, acknowledge first"
    r = live(next={"kind": "ask", "text": nxt}, cue=cue)
    assert r.next.text == nxt and r.cue == cue


def test_runaway_text_is_cut_between_words_with_an_ellipsis():
    r = live(cue="word " * 100)
    assert len(r.cue) <= 200 and r.cue.endswith("word…")


@pytest.mark.parametrize("promise", [
    "I'll give you an update within 30 minutes.",
    "I’ll call you back with a clear plan.",
    "We will fix this today.",
    "I'm going to stay on this with you.",
    "Someone will call you back.",
    "I can also arrange for a manager to call you back.",
    "I promise this gets sorted.",
    "You should hear from us by end of day.",
    "This should only take about 10 minutes.",
    "Expect an update shortly.",
    "Let me get back to you on that.",
    "I can confirm the ticket is where updates will appear.",
    "I can make sure the senior engineer gets the full history.",
])
def test_promises_and_times_are_removed_from_the_script(promise):
    r = live(say=f"I'm sorry about the trouble. {promise}")
    assert r.say == "I'm sorry about the trouble."


@pytest.mark.parametrize("say", [
    "I'm sorry you've had to call three times about this.",
    "Did this start in the last two days?",
    "Will you be able to restart the sync client?",
    "Did anyone call you back after the last ticket?",
    "I can't promise a fix time.",
    "Customers have seen the error since Tuesday morning.",
])
def test_ordinary_lines_and_questions_survive(say):
    assert live(say=say).say == say


def test_script_that_was_all_promise_falls_back_to_the_question():
    r = live(say="I'll call you back within 30 minutes.",
             next={"kind": "ask", "text": "What error do customers see?"})
    assert r.say == "What error do customers see?"


def test_script_that_was_all_promise_with_no_question_is_dropped():
    assert live(say="I'll call you back within 30 minutes.").say is None


def test_alternative_and_next_questions_are_filtered_too():
    r = live(alt=["I'll email you in ten minutes.", "Is it every user?"],
             next={"kind": "ask", "text": "I'll call you back within an hour."})
    assert r.alt == ["Is it every user?"] and r.next is None


def test_engineer_instruction_is_not_filtered():
    r = live(next={"kind": "do", "text": "Check what changed within the last 2 hours."})
    assert r.next.text == "Check what changed within the last 2 hours."


def test_client_email_has_no_promises_but_internal_notes_keep_them():
    email = ("Hi,\n\nThank you for your time on the phone. I will update you within the hour.\n\n"
             "Please send the exact error message.\n\nKind regards,")
    r = parse_model(json.dumps({
        "summary": "s", "call_type": "escalation", "issue_in_client_words": "i",
        "root_cause": {"status": "unknown", "text": ""}, "status": "escalated",
        "client_email": email, "ticket_note": "Engineer said: update within the hour."}), Report)
    assert r.client_email == ("Hi,\n\nThank you for your time on the phone.\n\n"
                              "Please send the exact error message.\n\nKind regards,")
    assert r.ticket_note == "Engineer said: update within the hour."


@pytest.mark.parametrize("name", ["live_guidance", "deep_troubleshoot", "post_call_report"])
def test_every_prompt_says_cli_account_context_is_not_the_client(name):
    text = (Path(__file__).parents[2] / "prompts" / f"{name}.md").read_text(encoding="utf-8")
    assert "not about the client" in text
