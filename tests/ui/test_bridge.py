import json

from oncall_copilot.ui.bridge import Bridge, PanelApi
from oncall_copilot.ui.model import PanelModel


class FakeWindow:
    def __init__(self):
        self.calls = []

    def evaluate_js(self, js):
        self.calls.append(js)


def test_push_after_attach_renders_current_view_and_follows_changes():
    m = PanelModel()
    b = Bridge(m, object())
    m.set_cue("early")  # before the page loaded: nothing to push to
    w = FakeWindow()
    b.attach(w)
    m.set_cue("Audio device changed")
    assert len(w.calls) == 2
    last = w.calls[-1]
    assert last.startswith("window.render(") and last.endswith(")")
    assert json.loads(last[len("window.render("):-1])["cue"] == "Audio device changed"


def test_push_survives_closed_window():
    class Dead:
        def evaluate_js(self, js):
            raise RuntimeError("closed")

    m = PanelModel()
    Bridge(m, object()).attach(Dead())
    m.set_cue("x")  # must not raise


def test_api_exposes_only_three_calls():
    api = PanelApi(lambda t: None, lambda: None, lambda: None)
    public = {n for n in dir(api) if not n.startswith("_")}
    assert public == {"start_call", "end_call", "toggle_drawer"}
