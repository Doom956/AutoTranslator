"""Keeps the app offline: only connections inside this PC are allowed."""
import ipaddress
import os
import socket


class OfflineError(OSError):
    """Raised when something tries to reach the network."""


_enforced = False


def _is_local(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(address) -> None:
    if isinstance(address, tuple) and not _is_local(address[0]):
        raise OfflineError(f"Blocked a connection to {address[0]}: this app works offline")


def enforce() -> None:
    """Block non-local connections for the whole process. Safe to call twice."""
    global _enforced
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if _enforced:
        return
    _enforced = True

    base = socket.socket

    class LocalSocket(base):
        def connect(self, address):
            _check(address)
            return super().connect(address)

        def connect_ex(self, address):
            _check(address)
            return super().connect_ex(address)

        def sendto(self, data, *args):
            _check(args[-1])
            return super().sendto(data, *args)

    lookup = socket.getaddrinfo

    def local_lookup(host, *args, **kwargs):
        if host is not None and not _is_local(host):
            raise OfflineError(f"Blocked a lookup of {host}: this app works offline")
        return lookup(host, *args, **kwargs)

    socket.socket = LocalSocket
    socket.getaddrinfo = local_lookup
