"""Hears what one app, or the whole PC, is playing.

Uses Windows' process loopback capture (Windows 10 2004 and later). This only
ever sees sound going out to the speakers or headphones, never the microphone.
"""
import ctypes
import logging
import os
import threading
import time
from ctypes import POINTER, byref, c_float, c_int, c_ubyte, c_uint32, c_uint64, c_void_p, c_wchar_p, wintypes
from dataclasses import dataclass
from typing import Callable

import comtypes
import numpy as np
import psutil
from comtypes import COMMETHOD, GUID, HRESULT, COMObject, IUnknown

RATE = 16000
log = logging.getLogger(__name__)


def _method(name, *args):
    return COMMETHOD([], HRESULT, name, *[(["in"], a) for a in args])


class IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = [
        _method("Initialize", c_int, c_uint32, ctypes.c_longlong, ctypes.c_longlong, c_void_p, c_void_p),
        _method("GetBufferSize", c_void_p),
        _method("GetStreamLatency", c_void_p),
        _method("GetCurrentPadding", c_void_p),
        _method("IsFormatSupported", c_int, c_void_p, c_void_p),
        _method("GetMixFormat", c_void_p),
        _method("GetDevicePeriod", c_void_p, c_void_p),
        _method("Start"),
        _method("Stop"),
        _method("Reset"),
        _method("SetEventHandle", wintypes.HANDLE),
        _method("GetService", POINTER(GUID), POINTER(c_void_p)),
    ]


class IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = [
        _method("GetBuffer", POINTER(c_void_p), POINTER(c_uint32), POINTER(c_uint32),
                POINTER(c_uint64), POINTER(c_uint64)),
        _method("ReleaseBuffer", c_uint32),
        _method("GetNextPacketSize", POINTER(c_uint32)),
    ]


class IActivateAudioInterfaceAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [_method("GetActivateResult", POINTER(ctypes.c_long), POINTER(POINTER(IUnknown)))]


class IActivateAudioInterfaceCompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [_method("ActivateCompleted", POINTER(IActivateAudioInterfaceAsyncOperation))]


class IAgileObject(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = []


class IAudioSessionControl(IUnknown):
    _iid_ = GUID("{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}")
    _methods_ = [
        _method("GetState", POINTER(c_int)),
        _method("GetDisplayName", c_void_p),
        _method("SetDisplayName", c_wchar_p, c_void_p),
        _method("GetIconPath", c_void_p),
        _method("SetIconPath", c_wchar_p, c_void_p),
        _method("GetGroupingParam", c_void_p),
        _method("SetGroupingParam", c_void_p, c_void_p),
        _method("RegisterAudioSessionNotification", c_void_p),
        _method("UnregisterAudioSessionNotification", c_void_p),
    ]


class IAudioSessionControl2(IAudioSessionControl):
    _iid_ = GUID("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
    _methods_ = [
        _method("GetSessionIdentifier", c_void_p),
        _method("GetSessionInstanceIdentifier", c_void_p),
        _method("GetProcessId", POINTER(c_uint32)),
        _method("IsSystemSoundsSession"),
        _method("SetDuckingPreference", wintypes.BOOL),
    ]


class IAudioSessionEnumerator(IUnknown):
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    _methods_ = [
        _method("GetCount", POINTER(c_int)),
        _method("GetSession", c_int, POINTER(POINTER(IAudioSessionControl))),
    ]


class IAudioSessionManager2(IUnknown):
    _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
    _methods_ = [
        _method("GetAudioSessionControl", c_void_p, c_uint32, c_void_p),
        _method("GetSimpleAudioVolume", c_void_p, c_uint32, c_void_p),
        _method("GetSessionEnumerator", POINTER(POINTER(IAudioSessionEnumerator))),
    ]


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [_method("Activate", POINTER(GUID), c_uint32, c_void_p, POINTER(c_void_p))]


class IMMDeviceCollection(IUnknown):
    _iid_ = GUID("{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}")
    _methods_ = [_method("GetCount", POINTER(c_uint32)), _method("Item", c_uint32, POINTER(POINTER(IMMDevice)))]


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [_method("EnumAudioEndpoints", c_int, c_uint32, POINTER(POINTER(IMMDeviceCollection)))]


@dataclass(frozen=True)
class App:
    pid: int
    name: str


def app_of(pid: int) -> App | None:
    """The top process of the app that owns `pid` (Discord plays sound from a helper)."""
    try:
        process = psutil.Process(pid)
        exe = process.name()
        while (parent := process.parent()) and parent.name() == exe:
            process = parent
        return App(process.pid, os.path.splitext(exe)[0])
    except psutil.Error:
        return None


def list_apps() -> list[App]:
    """Apps that currently have a sound session, sorted by name."""
    comtypes.CoInitialize()
    enumerator = comtypes.CoCreateInstance(GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), IMMDeviceEnumerator)
    devices = POINTER(IMMDeviceCollection)()
    enumerator.EnumAudioEndpoints(0, 1, byref(devices))  # playback devices that are active
    count = c_uint32()
    devices.GetCount(byref(count))
    found = {}
    for i in range(count.value):
        device = POINTER(IMMDevice)()
        devices.Item(i, byref(device))
        raw = c_void_p()
        device.Activate(byref(IAudioSessionManager2._iid_), 23, None, byref(raw))
        manager = ctypes.cast(raw, POINTER(IAudioSessionManager2))
        sessions = POINTER(IAudioSessionEnumerator)()
        manager.GetSessionEnumerator(byref(sessions))
        total = c_int()
        sessions.GetCount(byref(total))
        for j in range(total.value):
            control = POINTER(IAudioSessionControl)()
            sessions.GetSession(j, byref(control))
            pid = c_uint32()
            try:
                control.QueryInterface(IAudioSessionControl2).GetProcessId(byref(pid))
            except comtypes.COMError:
                continue
            app = app_of(pid.value) if pid.value else None
            if app and app.pid != os.getpid():
                found[app.pid] = app
    return sorted(found.values(), key=lambda a: a.name.lower())


class _LoopbackParams(ctypes.Structure):
    _fields_ = [("type", c_int), ("pid", c_uint32), ("mode", c_int)]


class _PropVariantBlob(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("reserved", ctypes.c_ushort * 3), ("size", c_uint32), ("data", c_void_p)]


class _WaveFormat(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("tag", ctypes.c_ushort), ("channels", ctypes.c_ushort), ("rate", c_uint32),
                ("bytes_per_second", c_uint32), ("block", ctypes.c_ushort), ("bits", ctypes.c_ushort),
                ("extra", ctypes.c_ushort)]


class _Handler(COMObject):
    _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

    def __init__(self):
        super().__init__()
        self.done = threading.Event()

    def ActivateCompleted(self, operation):
        self.done.set()
        return 0


def _activate(pid: int, exclude: bool):
    params = _LoopbackParams(1, pid, 1 if exclude else 0)
    variant = _PropVariantBlob(65, (ctypes.c_ushort * 3)(), ctypes.sizeof(params),
                               ctypes.cast(ctypes.pointer(params), c_void_p))
    handler = _Handler()
    operation = POINTER(IActivateAudioInterfaceAsyncOperation)()
    activate = ctypes.WinDLL("mmdevapi").ActivateAudioInterfaceAsync
    activate.argtypes = [c_wchar_p, POINTER(GUID), c_void_p, POINTER(IActivateAudioInterfaceCompletionHandler),
                         POINTER(POINTER(IActivateAudioInterfaceAsyncOperation))]
    activate.restype = HRESULT
    activate("VAD\\Process_Loopback", byref(IAudioClient._iid_), byref(variant),
             handler.QueryInterface(IActivateAudioInterfaceCompletionHandler), byref(operation))
    if not handler.done.wait(5):
        raise OSError("Windows did not start sound capture")
    result, unknown = ctypes.c_long(), POINTER(IUnknown)()
    operation.GetActivateResult(byref(result), byref(unknown))
    if result.value < 0:
        raise OSError(f"Windows refused sound capture (0x{result.value & 0xFFFFFFFF:08X})")
    return unknown.QueryInterface(IAudioClient)


class Capture:
    """Calls `on_audio` with 16 kHz mono float audio. Quiet stretches arrive as zeros."""

    def __init__(self, pid: int | None, on_audio: Callable[[np.ndarray], None],
                 on_error: Callable[[Exception], None] = lambda e: None):
        self._pid, self._on_audio, self._on_error = pid, on_audio, on_error
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self, timeout: float = 6) -> None:
        self._thread.start()
        self._ready.wait(timeout)

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(2)

    def _run(self) -> None:
        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
        try:
            self._capture()
        except Exception as error:
            log.exception("Sound capture stopped")
            self._on_error(error)
        finally:
            self._ready.set()

    def _capture(self) -> None:
        client = _activate(os.getpid() if self._pid is None else self._pid, exclude=self._pid is None)
        fmt = _WaveFormat(3, 1, RATE, RATE * 4, 4, 32, 0)  # 32-bit float, mono
        loopback, use_event, convert, quality = 0x20000, 0x40000, 0x80000000, 0x08000000
        client.Initialize(0, loopback | use_event | convert | quality, 200000, 0, byref(fmt), None)
        kernel = ctypes.WinDLL("kernel32")
        kernel.CreateEventW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        event = kernel.CreateEventW(None, False, False, None)
        try:
            client.SetEventHandle(event)
            raw = c_void_p()
            client.GetService(byref(IAudioCaptureClient._iid_), byref(raw))
            reader = ctypes.cast(raw, POINTER(IAudioCaptureClient))
            client.Start()
            self._ready.set()
            heard = time.monotonic()
            while not self._stop.is_set():
                kernel.WaitForSingleObject(event, 50)
                chunks = self._read(reader)
                now = time.monotonic()
                if chunks:
                    self._on_audio(np.concatenate(chunks))
                    heard = now
                elif now - heard >= 0.1:  # nothing is playing, so Windows sends nothing
                    self._on_audio(np.zeros(int((now - heard) * RATE), np.float32))
                    heard = now
            client.Stop()
        finally:
            kernel.CloseHandle(event)

    @staticmethod
    def _read(reader) -> list[np.ndarray]:
        chunks = []
        while True:
            waiting = c_uint32()
            reader.GetNextPacketSize(byref(waiting))
            if not waiting.value:
                return chunks
            data, frames, flags = c_void_p(), c_uint32(), c_uint32()
            reader.GetBuffer(byref(data), byref(frames), byref(flags), None, None)
            if flags.value & 2 or not data.value:  # marked as silent
                chunks.append(np.zeros(frames.value, np.float32))
            else:
                view = ctypes.cast(data, POINTER(c_float * frames.value)).contents
                chunks.append(np.frombuffer(view, np.float32).copy())
            reader.ReleaseBuffer(frames.value)
