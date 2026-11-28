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


def test_api_exposes_only_the_panel_calls():
    n = lambda *a: None  # noqa: E731
    api = PanelApi(n, n, n, n, n, n, n, n, n, n)
    public = {n for n in dir(api) if not n.startswith("_")}
    assert public == {"start_call", "end_call", "toggle_drawer", "answer", "think_deeper",
                      "mark_asked", "copy", "open_call_folder", "generate_report",
                      "dismiss_post_call"}


def test_concurrent_pushes_end_on_final_state():
    import threading

    m = PanelModel()
    w = FakeWindow()
    Bridge(m, object()).attach(w)

    def hammer(prefix):
        for i in range(100):
            m.set_cue(f"{prefix}{i}")

    ts = [threading.Thread(target=hammer, args=(p,)) for p in "ab"]
    [t.start() for t in ts]
    [t.join() for t in ts]
    m.set_cue("final")
    last = w.calls[-1]
    assert json.loads(last[len("window.render("):-1])["cue"] == "final"


def test_detach_makes_push_noop():
    m = PanelModel()
    b = Bridge(m, object())
    w = FakeWindow()
    b.attach(w)
    b.detach()
    m.set_cue("x")
    assert len(w.calls) == 1


def test_bridge_answer_calls_app():
    hits = []
    n = lambda *a: None  # noqa: E731
    api = PanelApi(n, n, n, lambda: hits.append("answer"), n, n, n, n, n, n)
    api.answer()
    assert hits == ["answer"]
