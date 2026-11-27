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


def test_partial_echo_detected_by_containment():
    # the mic caught only the first half of the client's sentence from the speakers
    mic = Segment("engineer", 10.0, 11.0, "can you restart the service")
    client = [Segment("client", 9.9, 12.5,
                      "can you restart the service and then check the sync logs")]
    assert is_echo(mic, client)


def test_short_reply_overlapping_client_is_not_echo():
    # a one-word acknowledgement is not judged by containment
    mic = Segment("engineer", 10.0, 10.4, "okay")
    client = [Segment("client", 9.9, 12.5, "okay so the sync stopped on monday")]
    assert not is_echo(mic, client)
