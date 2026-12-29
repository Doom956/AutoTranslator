"""The floating caption window."""
from datetime import datetime

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QScrollArea, QSizeGrip,
                               QSizePolicy, QToolButton, QVBoxLayout, QWidget)

from .pipeline import Caption, Line

EVERYTHING = "Everything I hear"
GLAZE, RIM, EDGE, PORCELAIN = "#17332E", "#1F423B", "#3E6A5F", "#F1F6F1"
DRAFT, OLD = "#C5D6CC", "#A3BFB3"
VOICES = ["#9FCDB9", "#F0C674", "#EFA58B", "#9CC4E8", "#C9B2E6"]  # one per person, readable on the glaze
KEEP = 200  # captions held for scrolling back
FONT = "'Atkinson Hyperlegible Next', 'Segoe UI Variable Text', 'Segoe UI', 'Microsoft YaHei UI'"
CHINESE = "'Noto Sans SC', 'Microsoft YaHei UI'"

STYLE = f"""
#window {{ background: {GLAZE}; border: 1px solid {EDGE}; border-radius: 10px; }}
#bar {{ background: {RIM}; border-top-left-radius: 9px; border-top-right-radius: 9px; }}
QScrollArea, #list {{ background: transparent; border: none; }}
QLabel {{ color: {PORCELAIN}; font-family: {FONT}; background: transparent; }}
#bar QLabel {{ color: #B9D3C6; font-size: 13px; }}
QPushButton, QToolButton {{ background: transparent; color: #DCEAE2; border: 1px solid transparent;
  border-radius: 6px; min-height: 26px; padding: 0 8px; font-family: {FONT}; font-size: 13px; }}
QPushButton:hover, QToolButton:hover {{ background: #2B544B; }}
QPushButton:checked {{ border-color: #7FB09E; }}
QToolButton#source {{ background: {GLAZE}; border-color: {EDGE}; padding-right: 20px; }}
QToolButton#source::menu-indicator {{ subcontrol-position: right center; right: 6px; }}
QMenu {{ background: {RIM}; color: {PORCELAIN}; border: 1px solid {EDGE}; font-family: {FONT}; font-size: 13px; }}
QMenu::item {{ padding: 6px 22px; }}
QMenu::item:selected {{ background: #2B544B; }}
QScrollBar:vertical {{ background: transparent; width: 8px; }}
QScrollBar::handle:vertical {{ background: {EDGE}; border-radius: 4px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
"""


def _label(selectable: bool = False) -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)  # captions are shown as text, never as markup
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
    if selectable:
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class VoiceLine(QFrame):
    """One person's words: Chinese above, English below."""

    def __init__(self):
        super().__init__()
        self.name, self.zh, self.en = _label(), _label(True), _label(True)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        for label in (self.name, self.zh, self.en):
            column.addWidget(label)

    def show_line(self, line: Line, final: bool, newest: bool, named: bool, zoom: float, chinese: bool) -> None:
        colour = VOICES[line.lane % len(VOICES)]
        missing = final and not line.en
        self.name.setText(f"Voice {line.lane + 1}")
        self.name.setVisible(named)
        self.name.setStyleSheet(f"color: {colour}; font-size: 12px;")
        self.zh.setText(line.zh)
        self.zh.setVisible((chinese or missing) and line.zh != line.en)  # English speech is shown once
        self.zh.setStyleSheet(f"color: {colour}; font-family: {CHINESE}; font-size: {round((17 if newest else 13) * zoom)}px;")
        self.en.setText(line.en or ("Translation failed for this line" if missing else "…"))
        colour = OLD if not newest or missing else PORCELAIN if final else DRAFT
        size = 14 if missing else 25 if newest else 15
        weight = 600 if newest and final and not missing else 400
        self.en.setStyleSheet(f"color: {colour}; font-size: {round(size * zoom)}px; font-weight: {weight};")


class Entry(QWidget):
    def __init__(self, caption: Caption):
        super().__init__()
        self.caption, self.at = caption, datetime.now()
        self._lines: list[VoiceLine] = []
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.setSpacing(8)

    def draw(self, newest: bool, named: bool, zoom: float, chinese: bool) -> None:
        while len(self._lines) < len(self.caption.lines):
            self._lines.append(VoiceLine())
            self._column.addWidget(self._lines[-1])
        for i, widget in enumerate(self._lines):
            widget.setVisible(i < len(self.caption.lines))
            if i < len(self.caption.lines):
                widget.show_line(self.caption.lines[i], self.caption.final, newest, named, zoom, chinese)


class CaptionWindow(QWidget):
    captioned = Signal(object)  # Caption, may be sent from any thread
    noted = Signal(str)  # status text, may be sent from any thread
    source_chosen = Signal(str)
    paused = Signal(bool)
    hidden = Signal()

    def __init__(self, list_names, zoom: float = 1.0, chinese: bool = True, source: str = EVERYTHING):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Call Captions")
        self.setStyleSheet(STYLE)
        self.setMinimumSize(420, 200)
        self.resize(680, 290)
        self.zoom, self.chinese, self.source = zoom, chinese, source
        self._list_names, self._entries, self._drag = list_names, {}, None
        self._voices_heard: set[int] = set()

        frame = QFrame(objectName="window")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        column = QVBoxLayout(frame)
        column.setContentsMargins(1, 1, 1, 1)
        column.setSpacing(0)
        column.addWidget(self._make_bar())

        self._list = QWidget(objectName="list")
        self._rows = QVBoxLayout(self._list)
        self._rows.setContentsMargins(20, 14, 16, 4)
        self._rows.setSpacing(14)
        self._rows.addStretch(1)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._list)
        self._scroll.viewport().setAutoFillBackground(False)
        bar = self._scroll.verticalScrollBar()
        self._follow = True
        bar.rangeChanged.connect(lambda _, end: self._follow and bar.setValue(end))
        bar.valueChanged.connect(self._scrolled)
        column.addWidget(self._scroll, 1)

        foot = QHBoxLayout()
        foot.setContentsMargins(20, 0, 4, 4)
        self._status = _label()
        self._status.setStyleSheet(f"color: {OLD}; font-size: 13px;")
        foot.addWidget(self._status, 1)
        foot.addWidget(QSizeGrip(self), 0, Qt.AlignmentFlag.AlignBottom)
        column.addLayout(foot)

        self.captioned.connect(self.add)
        self.noted.connect(self.note)

    def _make_bar(self) -> QFrame:
        bar = QFrame(objectName="bar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(18, 6, 8, 6)
        row.setSpacing(4)
        row.addWidget(QLabel("Listening to"))
        self._picker = QToolButton(objectName="source", text=self.source)
        self._picker.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self._picker.setAccessibleName("App to listen to")
        self._menu = QMenu(self._picker)
        self._menu.aboutToShow.connect(self._fill_menu)
        self._picker.setMenu(self._menu)
        row.addWidget(self._picker)
        row.addStretch(1)

        def button(text, tip, action, checkable=False, checked=False):
            made = QPushButton(text, toolTip=tip, checkable=checkable, checked=checked)
            made.setAccessibleName(tip)
            made.clicked.connect(action)
            row.addWidget(made)
            return made

        button("A−", "Smaller text", lambda: self.set_zoom(self.zoom - 0.1))
        button("A+", "Larger text", lambda: self.set_zoom(self.zoom + 0.1))
        button("中", "Show Chinese", self._toggle_chinese, True, self.chinese)
        button("Save", "Save this call's captions to a text file", self.save)
        self._pause = button("Pause", "Pause captions", self._toggle_pause, True)
        self._pause.setFixedWidth(68)
        button("✕", "Hide. Captions stay ready in the tray", self.hide)
        return bar

    # what the user can do

    def _fill_menu(self) -> None:
        self._menu.clear()
        for name in [EVERYTHING, *sorted(set(self._list_names()) | ({self.source} - {EVERYTHING}), key=str.lower)]:
            action = self._menu.addAction(name, lambda n=name: self.choose(n))
            action.setCheckable(True)
            action.setChecked(name == self.source)

    def choose(self, name: str) -> None:
        self.source = name
        self._picker.setText(name)
        self.source_chosen.emit(name)

    def set_zoom(self, zoom: float) -> None:
        self.zoom = min(1.8, max(0.7, round(zoom, 1)))
        self._redraw()

    def _toggle_chinese(self, on: bool) -> None:
        self.chinese = on
        self._redraw()

    def _toggle_pause(self, on: bool) -> None:
        self._pause.setText("Resume" if on else "Pause")
        self.paused.emit(on)

    def transcript(self) -> str:
        lines = []
        for entry in self._entries.values():
            if entry.caption.final:
                for line in entry.caption.lines:
                    said = dict.fromkeys((line.zh, line.en))  # English speech is written once
                    lines += [f"[{entry.at:%H:%M:%S}] Voice {line.lane + 1}", *(f"  {text}" for text in said), ""]
        return "\n".join(lines)

    def save(self) -> None:
        text = self.transcript()
        if not text:
            return self.note("Nothing to save yet")
        path, _ = QFileDialog.getSaveFileName(None, "Save captions", f"Call {datetime.now():%Y-%m-%d %H.%M}.txt",
                                              "Text files (*.txt)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as file:
                    file.write(text)
                self.note(f"Saved to {path}")
            except OSError as error:
                self.note(f"Could not save: {error.strerror}. Try another folder.")

    # what the app shows

    def note(self, text: str) -> None:
        self._status.setText(text)

    def add(self, caption: Caption) -> None:
        entry = self._entries.get(caption.id)
        if not caption.lines:
            if entry:  # the draft turned out to be nothing
                del self._entries[caption.id]
                entry.deleteLater()
                self._redraw(last_only=True)
            return
        if entry and entry.caption.final:
            return
        self.note("")
        if entry:
            entry.caption = caption
        else:
            entry = self._entries[caption.id] = Entry(caption)
            self._rows.addWidget(entry)
            while len(self._entries) > KEEP:
                self._entries.pop(next(iter(self._entries))).deleteLater()
        heard = len(self._voices_heard)
        if caption.final:
            self._voices_heard |= {line.lane for line in caption.lines}
        self._redraw(last_only=heard == len(self._voices_heard) or len(self._voices_heard) < 2)

    def _redraw(self, last_only: bool = False) -> None:
        entries = list(self._entries.values())
        for i, entry in enumerate(entries):
            if not last_only or i >= len(entries) - 2:
                named = len(self._voices_heard) > 1 or len(entry.caption.lines) > 1
                entry.draw(i == len(entries) - 1, named, self.zoom, self.chinese)

    def _scrolled(self, value: int) -> None:
        self._follow = value >= self._scroll.verticalScrollBar().maximum() - 4

    # moving and hiding

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event) -> None:
        if self._drag is not None:
            self.move(event.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, event) -> None:
        self._drag = None

    def hideEvent(self, event) -> None:
        self.hidden.emit()

    def place(self, spot: QPoint | None) -> None:
        """Where it was last time, or bottom centre if that screen is gone."""
        if spot and QGuiApplication.screenAt(spot + QPoint(60, 20)):
            return self.move(spot)
        area = QGuiApplication.primaryScreen().availableGeometry()
        self.move(area.center().x() - self.width() // 2, area.bottom() - self.height() - 40)
