"""Chinese to English, using Hy-MT2 in a llama.cpp server that only this PC can reach."""
import ctypes
import http.client
import json
import logging
import os
import secrets
import socket
import subprocess
import threading
import time
from ctypes import wintypes

from .paths import LLAMA_SERVER, LOGS, TRANSLATION_MODEL

PROMPT = "将以下文本翻译成英语,注意只需要输出翻译后的结果,不要额外解释:\n\n"
log = logging.getLogger(__name__)


class TranslationError(RuntimeError):
    pass


def _tie_to_this_process(process: subprocess.Popen):
    """Have Windows end the server if this app ends for any reason, even a crash."""
    class Limits(ctypes.Structure):
        _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("sizes", ctypes.c_size_t * 2),
                    ("active", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD * 2),
                    ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    limits = Limits(flags=0x2000)  # end everything in the job when the job closes
    if not (kernel.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, int(process._handle))):
        log.warning("Could not tie the translator to this app (error %s)", ctypes.get_last_error())
    return job


class Translator:
    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._start()

    def _start(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self._port = probe.getsockname()[1]
        self._key = secrets.token_hex(16)
        LOGS.mkdir(parents=True, exist_ok=True)
        with open(LOGS / "translator.log", "wb") as output:
            self._process = subprocess.Popen(
                [str(LLAMA_SERVER), "-m", str(TRANSLATION_MODEL), "--host", "127.0.0.1", "--port", str(self._port),
                 "-ngl", "99", "-c", "2048", "-np", "1", "--log-verbosity", "1"],
                stdout=output, stderr=output, creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "LLAMA_API_KEY": self._key})
        self._job = _tie_to_this_process(self._process)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                break
            try:
                self._request("GET", "/health", None, 2)
                self._ask("你好,很高兴认识你。")
                return
            except (OSError, TranslationError, http.client.HTTPException):
                time.sleep(0.2)
        self.close()
        raise TranslationError(f"The translator did not start. Details: {LOGS / 'translator.log'}")

    def _request(self, method: str, path: str, body, timeout: float) -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        try:
            connection.request(method, path, json.dumps(body) if body else None,
                               {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
            response = connection.getresponse()
            data = response.read()
            if response.status != 200:
                raise TranslationError(f"Translator answered {response.status}")
            return json.loads(data)
        finally:
            connection.close()

    def _ask(self, zh: str, start: str = "") -> str:
        messages = [{"role": "user", "content": PROMPT + zh}]
        if start:  # the model carries on from these words
            messages.append({"role": "assistant", "content": start})
        answer = self._request("POST", "/v1/chat/completions", {
            "messages": messages,
            "temperature": 0, "max_tokens": 40 + len(zh) * 2}, 15)
        text = answer["choices"][0]["message"]["content"]
        return (text if text.startswith(start) else start + text).strip()  # the server may repeat `start`

    def translate(self, zh: str, start: str = "") -> str:
        """English for `zh`, beginning with the words in `start`. Restarts the server once if it has died."""
        if not zh:
            return ""
        with self._lock:
            try:
                return self._ask(zh, start)
            except (OSError, http.client.HTTPException):
                log.warning("Translator stopped answering, restarting it")
                self.close()
                self._start()
                return self._ask(zh, start)

    def close(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.kill()
            self._process.wait(5)
