import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from captions.pipeline import Caption, Line
from captions.window import CaptionWindow


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication(["test", "-platform", "offscreen"])
    made = CaptionWindow(lambda: ["Discord"])
    made.show()
    yield made
    made.close()
    app.processEvents()


def visible(window):
    return [(w.zh.text(), w.en.text()) for e in window._entries.values() for w in e._lines if not w.isHidden()]


def test_never_takes_focus_and_stays_on_top(window):
    assert window.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    assert window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint


def test_two_people_at_once_show_together_with_names(window):
    window.add(Caption(1, True, (Line(0, "你好", "Hello"), Line(1, "等一下", "Wait"))))
    lines = window._entries[1]._lines
    assert visible(window) == [("你好", "Hello"), ("等一下", "Wait")]
    assert [w.name.text() for w in lines if not w.name.isHidden()] == ["Voice 1", "Voice 2"]


def test_final_replaces_draft_and_late_draft_is_ignored(window):
    window.add(Caption(1, False, (Line(0, "你", "You"), Line(1, "x", "y"))))
    window.add(Caption(1, True, (Line(0, "你好", "Hello"),)))
    window.add(Caption(1, False, (Line(0, "你", "You"),)))
    assert visible(window) == [("你好", "Hello")]


def test_empty_final_removes_the_draft(window):
    window.add(Caption(1, False, (Line(0, "嗯", "Mm"),)))
    window.add(Caption(1, True, ()))
    assert visible(window) == []


def test_failed_translation_shows_chinese_even_when_chinese_is_off(window):
    window._toggle_chinese(False)
    window.add(Caption(1, True, (Line(0, "你好", ""),)))
    line = window._entries[1]._lines[0]
    assert not line.zh.isHidden() and "failed" in line.en.text()


def test_captions_are_never_treated_as_markup(window):
    window.add(Caption(1, True, (Line(0, "x", "<b>hi</b>"),)))
    assert window._entries[1]._lines[0].en.textFormat() == Qt.TextFormat.PlainText


def test_transcript_has_finals_only(window):
    window.add(Caption(1, True, (Line(0, "你好", "Hello"),)))
    window.add(Caption(2, False, (Line(0, "等", "Wa"),)))
    assert "Hello" in window.transcript() and "Wa" not in window.transcript()


def test_picking_an_app(window):
    chosen = []
    window.source_chosen.connect(chosen.append)
    window._fill_menu()
    names = [action.text() for action in window._menu.actions()]
    assert names == ["Everything I hear", "Discord"]
    window._menu.actions()[1].trigger()
    assert chosen == ["Discord"] and window._picker.text() == "Discord"


def test_english_speech_is_shown_once(window):
    window.add(Caption(1, True, (Line(0, "Sounds good.", "Sounds good."),)))
    line = window._entries[1]._lines[0]
    assert line.zh.isHidden() and line.en.text() == "Sounds good."
    assert window.transcript().count("Sounds good.") == 1
