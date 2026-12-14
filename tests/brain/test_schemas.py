import json

import pytest

from oncall_copilot.brain.schemas import DeepReply, LiveReply, Report, parse_live_reply, parse_model


@pytest.mark.parametrize("raw", ['{"chg":0}', '```json\n{"chg":0}\n```', 'Sure! {"chg":0}'])
def test_parse_tolerant(raw):
    assert parse_live_reply(raw).chg == 0


@pytest.mark.parametrize("raw", [None, "", "not json", '{"chg":1, "say": "trunc', '[1]', '{"chg":"x"}'])
def test_parse_bad_returns_none(raw):
    assert parse_live_reply(raw) is None


def test_limits_clamped():
    r = parse_live_reply(json.dumps({
        "chg": 1, "say": "x" * 500, "alt": ["a" * 200] * 5, "facts": ["f" * 100] * 9,
        "cue": "c" * 100, "next": {"kind": "ask", "text": "t" * 300, "src": "general"}}))
    assert len(r.say) <= 400 and len(r.alt) == 2 and len(r.alt[0]) <= 180
    assert len(r.facts) == 5 and len(r.facts[0]) <= 120
    assert len(r.cue) <= 200 and len(r.next.text) <= 180


def test_braces_inside_strings_and_trailing_text():
    r = parse_live_reply('x {"chg":1,"say":"use {a} and }"} trailing {"chg":0}')
    assert r.say == "use {a} and }"


def test_bad_next_kind_is_none():
    assert parse_live_reply('{"chg":1,"next":{"kind":"zzz","text":"t","src":"general"}}') is None


def test_defaults():
    r = parse_live_reply('{"chg":0}')
    assert r.say is None and r.next is None and r.alt == [] and r.needs_deeper is False


def test_deep_and_report():
    d = parse_model('{"hypotheses":[{"text":"a","likelihood":"high","evidence":"e","src":"general"}],'
                    '"next_steps":["x"],"ruled_out":["y"]}', DeepReply)
    assert d.hypotheses[0].text == "a" and d.next_steps == ["x"]
    assert parse_model("nope", DeepReply) is None
    rep = parse_model(json.dumps({
        "summary": "s", "call_type": "troubleshooting", "issue_in_client_words": "i", "timeline": ["t"],
        "root_cause": {"status": "suspected", "text": "r", "evidence": "e"}, "status": "in_progress",
        "next_steps": [{"text": "n", "owner": "engineer", "due": "tomorrow"}], "open_questions": [],
        "client_email": "hi", "ticket_note": "n", "coaching": {"went_well": ["a"], "try_next": ["b"]}}), Report)
    assert rep.status == "in_progress" and rep.next_steps[0].owner == "engineer"
    assert parse_model('{"summary":"only"}', Report) is None


def test_chg_must_be_0_or_1():
    assert parse_live_reply('{"chg":2}') is None
    assert parse_live_reply('{"chg":-1}') is None
    assert parse_live_reply('{"chg":1}').chg == 1


def test_deep_clamps():
    h = {"text": "t" * 600, "likelihood": "high", "evidence": "e" * 600, "src": "general"}
    d = parse_model(json.dumps({"hypotheses": [h] * 5}), DeepReply)
    assert len(d.hypotheses) == 3 and len(d.hypotheses[0].text) == 240 and len(d.hypotheses[0].evidence) == 240


def test_tech_field_is_kept_clipped_and_not_stripped_of_commands():
    from oncall_copilot.brain.schemas import parse_live_reply
    r = parse_live_reply('{"chg":1,"say":"Is the light on?","tech":"L1: ICX show interfaces brief"}')
    assert r.tech == "L1: ICX show interfaces brief"
    long = parse_live_reply('{"chg":1,"tech":"' + "word " * 200 + '"}')
    assert len(long.tech) <= 400
    assert parse_live_reply('{"chg":0}').tech is None
