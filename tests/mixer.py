"""Reads the Windows volume mixer. An app muted there also reaches the captions as silence."""
import ctypes
from ctypes import POINTER, byref, c_float, c_int, c_uint32, c_void_p

import comtypes
import psutil
from comtypes import GUID, IUnknown

from captions.capture import (IAudioSessionControl, IAudioSessionControl2, IAudioSessionEnumerator,
                              IAudioSessionManager2, IMMDevice, IMMDeviceCollection, IMMDeviceEnumerator, _method)


class ISimpleAudioVolume(IUnknown):
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    _methods_ = [_method("SetMasterVolume", c_float, c_void_p), _method("GetMasterVolume", POINTER(c_float)),
                 _method("SetMute", c_int, c_void_p), _method("GetMute", POINTER(c_int))]


def is_muted(pid: int) -> bool:
    family = {pid, *(p.pid for p in psutil.Process(pid).children(recursive=True))}  # venv python starts another
    comtypes.CoInitialize()
    enumerator = comtypes.CoCreateInstance(GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), IMMDeviceEnumerator)
    devices, count = POINTER(IMMDeviceCollection)(), c_uint32()
    enumerator.EnumAudioEndpoints(0, 1, byref(devices))
    devices.GetCount(byref(count))
    for i in range(count.value):
        device, raw = POINTER(IMMDevice)(), c_void_p()
        devices.Item(i, byref(device))
        device.Activate(byref(IAudioSessionManager2._iid_), 23, None, byref(raw))
        sessions, total = POINTER(IAudioSessionEnumerator)(), c_int()
        ctypes.cast(raw, POINTER(IAudioSessionManager2)).GetSessionEnumerator(byref(sessions))
        sessions.GetCount(byref(total))
        for j in range(total.value):
            control, owner = POINTER(IAudioSessionControl)(), c_uint32()
            sessions.GetSession(j, byref(control))
            control.QueryInterface(IAudioSessionControl2).GetProcessId(byref(owner))
            if owner.value in family:
                volume, level, mute = control.QueryInterface(ISimpleAudioVolume), c_float(), c_int()
                volume.GetMasterVolume(byref(level))
                volume.GetMute(byref(mute))
                return bool(mute.value) or level.value == 0
    return False
