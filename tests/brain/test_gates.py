from oncall_copilot.brain.gates import TurnGate, is_backchannel
from oncall_copilot.session.models import Segment


def _client(text: str, end: float) -> Segment:
    return Segment(speaker="client", start=end - 1.0, end=end, text=text)


def test_backchannel_phrases():
    assert is_backchannel("Okay.") is True
    assert is_backchannel("mm-hmm") is True


def test_short_question_is_not_backchannel():
    assert is_backchannel("Is it down?") is False


def test_substantive_not_backchannel():
    assert is_backchannel("The checkout page started throwing errors after lunch") is False


def test_not_ready_before_quiet():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.note_client_segment(_client("The export job keeps failing on Tuesdays", end=10.0))
    assert gate.ready(now=10.5, engineer_speaking=False, client_speaking=False) is False
    assert gate.ready(now=11.0, engineer_speaking=False, client_speaking=False) is True


def test_not_ready_within_min_gap():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.mark_fired(100.0)
    gate.note_client_segment(_client("Can you check the login logs for me", end=102.0))
    assert gate.ready(now=103.0, engineer_speaking=False, client_speaking=False) is False
    assert gate.ready(now=106.0, engineer_speaking=False, client_speaking=False) is True


def test_ready_after_quiet_and_gap():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.mark_fired(0.0)
    gate.note_client_segment(_client("Why did the invoice total change", end=20.0))
    assert gate.ready(now=21.0, engineer_speaking=False, client_speaking=False) is True


def test_speaking_blocks_ready():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.note_client_segment(_client("Why did the invoice total change", end=20.0))
    assert gate.ready(now=30.0, engineer_speaking=True, client_speaking=False) is False
    assert gate.ready(now=30.0, engineer_speaking=False, client_speaking=True) is False


def test_backchannel_only_does_not_arm():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.mark_fired(0.0)
    gate.note_client_segment(_client("ok", end=10.0))
    gate.note_client_segment(_client("mm-hmm", end=12.0))
    assert gate.ready(now=20.0, engineer_speaking=False, client_speaking=False) is False


def test_force_bypasses_and_is_consumed_by_fire():
    gate = TurnGate(min_gap_s=6.0, quiet_s=1.0)
    gate.mark_fired(100.0)
    gate.note_client_segment(_client("ok", end=100.5))
    gate.force()
    assert gate.ready(now=100.6, engineer_speaking=True, client_speaking=True) is True
    gate.mark_fired(100.6)
    assert gate.ready(now=200.0, engineer_speaking=False, client_speaking=False) is False
