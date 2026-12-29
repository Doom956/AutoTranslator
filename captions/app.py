"""Starts the app: window, tray icon, hotkey and models."""
import ctypes
import logging
import logging.handlers
import os
import sys
import threading
from ctypes import wintypes

from . import offline
from .paths import HOME, LOGS

HOTKEY = "Ctrl+Alt+C"
GPU_SHARE = 4.0  # GB this app may use for speech, leaving room for the translator and the desktop
log = logging.getLogger(__name__)


def _prepare() -> None:
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:  # no console when started from the shortcut
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    LOGS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", handlers=[
        logging.handlers.RotatingFileHandler(LOGS / "app.log", maxBytes=500_000, backupCount=1, encoding="utf-8")])
    offline.enforce()


def load_pipeline(on_caption):
    """Loads every model. Returns (pipeline, translator)."""
    import torch

    from .asr import Transcriber
    from .pipeline import Pipeline
    from .segment import Segmenter
    from .translate import Translator
    from .voices import Voices
    if not torch.cuda.is_available():
        raise RuntimeError("The graphics card is not available")
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_SHARE / total))
    segmenter, voices, transcriber = Segmenter(), Voices(), Transcriber()
    translator = Translator()
    return Pipeline(segmenter, voices, transcriber, translator, on_caption), translator


def _icon():
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
    picture = QPixmap(256, 256)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#17332E"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(QRectF(8, 8, 240, 240), 48, 48)
    painter.setPen(QColor("#9FCDB9"))
    font = QFont("Microsoft YaHei UI")
    font.setPixelSize(170)
    painter.setFont(font)
    painter.drawText(QRectF(8, 0, 240, 240), Qt.AlignmentFlag.AlignCenter, "中")
    painter.end()
    return QIcon(picture)


def main() -> int:
    _prepare()
    from PySide6.QtCore import QAbstractNativeEventFilter, QSettings
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

    from .capture import list_apps
    from .listener import Listener, open_call_app
    from .window import EVERYTHING, CaptionWindow

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("CallCaptions")
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(_icon())

    other = QLocalSocket()
    other.connectToServer("CallCaptions")
    if other.waitForConnected(300):  # already running, and that copy now shows its window
        return 0
    server = QLocalServer()
    QLocalServer.removeServer("CallCaptions")
    server.listen("CallCaptions")

    saved = QSettings(str(HOME / "settings.ini"), QSettings.Format.IniFormat)
    window = CaptionWindow(lambda: [a.name for a in list_apps()], float(saved.value("zoom", 1.0)),
                           saved.value("chinese", "true") == "true", saved.value("source") or open_call_app() or EVERYTHING)
    if saved.value("size"):
        window.resize(saved.value("size"))
    window.place(saved.value("spot"))
    server.newConnection.connect(window.show)

    def toggle():
        window.setVisible(not window.isVisible())

    tray = QSystemTrayIcon(app.windowIcon(), app)
    menu = QMenu()
    menu.addAction(f"Show or hide captions ({HOTKEY})", toggle)
    menu.addAction("Quit", app.quit)
    tray.setContextMenu(menu)
    tray.setToolTip("Call Captions")
    tray.activated.connect(lambda why: why == QSystemTrayIcon.ActivationReason.Trigger and toggle())
    tray.show()

    class Hotkey(QAbstractNativeEventFilter):
        def nativeEventFilter(self, kind, message):
            if bytes(kind) == b"windows_generic_MSG" and wintypes.MSG.from_address(int(message)).message == 0x0312:
                toggle()
                return True, 0
            return False, 0

    hotkey = Hotkey()
    app.installNativeEventFilter(hotkey)
    control, alt, no_repeat = 0x2, 0x1, 0x4000
    if not ctypes.windll.user32.RegisterHotKey(None, 1, control | alt | no_repeat, ord("C")):
        log.warning("%s is already used by another app", HOTKEY)

    ready = {}

    def load():
        try:
            pipeline, translator = load_pipeline(window.captioned.emit)
        except Exception as error:
            log.exception("Could not start")
            window.noted.emit(f"Couldn't start: {error}. Close games or other heavy apps, then open this again.")
            return
        listener = Listener(pipeline.feed, window.noted.emit)
        ready.update(pipeline=pipeline, translator=translator, listener=listener)

        def listen(name):
            if not ready.get("paused"):
                listener.listen(None if name == EVERYTHING else name)

        def pause(on):
            ready["paused"] = on
            listener.pause() if on else listen(window.source)

        ready["listen"], ready["pause"] = listen, pause
        pause(window._pause.isChecked())

    window.source_chosen.connect(lambda name: "listen" in ready and ready["listen"](name))
    window.paused.connect(lambda on: "pause" in ready and ready["pause"](on))
    window.note("Getting ready. This takes about 20 seconds.")
    window.show()
    threading.Thread(target=load, name="load", daemon=True).start()

    def finish():
        for name, value in (("zoom", window.zoom), ("chinese", "true" if window.chinese else "false"),
                            ("source", window.source), ("size", window.size()), ("spot", window.pos())):
            saved.setValue(name, value)
        saved.sync()
        tray.hide()
        if ready:
            ready["listener"].close()
            ready["pipeline"].close()
            ready["translator"].close()

    app.aboutToQuit.connect(finish)
    code = app.exec()
    logging.shutdown()
    os._exit(code)  # frees the graphics memory at once, without waiting for model threads
