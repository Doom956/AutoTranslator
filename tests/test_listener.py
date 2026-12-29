import time

from captions import listener
from captions.capture import App


class FakeCapture:
    made = []

    def __init__(self, pid, on_audio, on_error):
        self.pid, self.running, self.on_error = pid, False, on_error
        self.made.append(self)

    def start(self):
        self.running = True

    def stop(self):
        self.running = False


def test_follows_an_app_that_closes_and_reopens(monkeypatch):
    monkeypatch.setattr(listener, "CHECK_EVERY", 0.02)
    FakeCapture.made, notes, open_app = [], [], {"app": None}
    made = listener.Listener(lambda a: None, notes.append, FakeCapture, lambda name: open_app["app"])
    try:
        made.listen("Discord")
        time.sleep(0.1)
        assert FakeCapture.made == [] and "isn't open" in notes[-1]
        open_app["app"] = App(10, "Discord")
        time.sleep(0.1)
        assert [c.pid for c in FakeCapture.made if c.running] == [10] and "Listening" in notes[-1]
        open_app["app"] = App(11, "Discord")
        time.sleep(0.1)
        assert [c.pid for c in FakeCapture.made if c.running] == [11]
        FakeCapture.made[-1].on_error(OSError("lost"))
        time.sleep(0.1)
        assert len(FakeCapture.made) == 3 and FakeCapture.made[-1].running
        made.pause()
        time.sleep(0.1)
        assert not any(c.running for c in FakeCapture.made) and notes[-1] == "Paused"
        made.listen(None)
        time.sleep(0.1)
        assert FakeCapture.made[-1].pid is None and FakeCapture.made[-1].running
    finally:
        made.close()


def test_first_start_prefers_an_open_call_app():
    assert listener.open_call_app(lambda name: App(5, "Zoom") if name == "Zoom" else None) == "Zoom"
    assert listener.open_call_app(lambda name: None) is None
