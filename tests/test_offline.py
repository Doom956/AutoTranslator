import subprocess
import sys

CODE = """
import socket, threading
from captions import offline
offline.enforce()
server = socket.create_server(("127.0.0.1", 0))
socket.create_connection(server.getsockname(), 2).close()
for target in (("1.1.1.1", 80), ("example.com", 80)):
    try:
        socket.create_connection(target, 2)
    except offline.OfflineError:
        continue
    raise SystemExit(f"reached {target}")
try:
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("8.8.8.8", 53))
except offline.OfflineError:
    print("blocked")
"""


def test_only_this_pc_is_reachable():
    done = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=30)
    assert done.stdout.strip() == "blocked", done.stderr
