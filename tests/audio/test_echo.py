from oncall_copilot.audio.echo import is_echo
from oncall_copilot.session.models import Segment


def test_echo_detected():
    mic = Segment("engineer", 10.0, 12.0, "it's been failing since monday")
    client = [Segment("client", 9.8, 11.8, "it has been failing since Monday")]
    assert is_echo(mic, client)


def test_not_echo_when_no_overlap_in_time():
    mic = Segment("engineer", 30.0, 32.0, "it's been failing since monday")
    client = [Segment("client", 9.8, 11.8, "it has been failing since Monday")]
    assert not is_echo(mic, client)


def test_not_echo_when_text_differs():
    mic = Segment("engineer", 10.0, 12.0, "let me check the logs for you")
    client = [Segment("client", 9.8, 11.8, "it has been failing since Monday")]
    assert not is_echo(mic, client)
