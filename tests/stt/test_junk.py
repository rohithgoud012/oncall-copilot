import pytest

from oncall_copilot.stt.junk import clean_final, collapse_repeats


def test_collapses_runaway_phrase_repeat():
    s = ", ".join(["ERR.SYNC.TIMEOUT"] * 50)
    assert collapse_repeats(s) == "ERR.SYNC.TIMEOUT"

def test_collapses_multiword_repeat_and_keeps_rest():
    assert collapse_repeats("it says sync policy sync policy sync policy now") == "it says sync policy now"

def test_two_repeats_are_kept():
    assert collapse_repeats("very very good") == "very very good"

def test_buzzwords_pass_untouched():
    assert clean_final("ExampleProduct shows ERR_SYNC_TIMEOUT", True) == ("ExampleProduct shows ERR_SYNC_TIMEOUT", "")

@pytest.mark.parametrize("text,reason", [("", "empty"), (" ... ", "empty"), ("Um.", "filler"), ("hmm", "filler")])
def test_drops(text, reason):
    assert clean_final(text, True) == (None, reason)

def test_no_voice_drops_even_real_words():
    assert clean_final("Thank you very much, see you again soon!", False) == (None, "no_voice")

def test_okay_is_not_a_filler():
    assert clean_final("Okay.", True) == ("Okay.", "")
