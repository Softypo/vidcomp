"""Child process management for the engine servers (DITTO, OmniVoice).

Children are put in a Windows Job Object with KILL_ON_JOB_CLOSE, so they die
with the app even if it crashes or its console is closed: no orphaned
processes holding GPU memory.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
import time

import httpx

from . import paths
from .log import log

_job = None


def _job_handle():
    global _job
    if _job is not None or os.name != "nt":
        return _job
    try:
        k32 = ctypes.windll.kernel32

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong),
                        ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", ctypes.c_uint32),
                        ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t),
                        ("ActiveProcessLimit", ctypes.c_uint32),
                        ("Affinity", ctypes.c_size_t),
                        ("PriorityClass", ctypes.c_uint32),
                        ("SchedulingClass", ctypes.c_uint32)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32.CreateJobObjectW.restype = ctypes.c_void_p
        job = k32.CreateJobObjectW(None, None)
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        k32.SetInformationJobObject(ctypes.c_void_p(job), 9, ctypes.byref(info), ctypes.sizeof(info))
        _job = job
    except Exception as e:  # pragma: no cover
        log.warning(f"job object unavailable: {e}")
        _job = 0
    return _job


def _assign(proc: subprocess.Popen):
    job = _job_handle()
    if not job:
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        h = k32.OpenProcess(0x1F0FFF, False, proc.pid)
        k32.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(h))
        k32.CloseHandle(ctypes.c_void_p(h))
    except Exception:
        pass


class EngineProcess:
    """A lazily started HTTP engine server running in its own venv."""

    def __init__(self, name: str, script: str, args_fn, port_fn, health_path="/health",
                 ready_fn=None, start_timeout=900):
        self.name = name
        self.script = script
        self.args_fn = args_fn
        self.port_fn = port_fn
        self.health_path = health_path
        self.ready_fn = ready_fn or (lambda j: bool(j.get("ok")))
        self.start_timeout = start_timeout
        self.proc: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.last_used = 0.0
        self.error = ""
        self.started_at = 0.0

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port_fn()}"

    def installed(self):
        return paths.engine_installed(self.name)

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def health(self, timeout=2.0):
        try:
            r = httpx.get(self.url + self.health_path, timeout=timeout)
            return r.json() if r.status_code == 200 else None
        except Exception:
            return None

    def ready(self):
        h = self.health()
        return bool(h) and self.ready_fn(h)

    def start(self):
        with self.lock:
            if self.running():
                return
            if not self.installed():
                raise RuntimeError(f"{self.name} engine is not installed")
            cwd = os.path.join(paths.ENGINES, self.name)
            env = dict(os.environ)
            env["HF_HOME"] = paths.HF_HOME
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            logf = open(os.path.join(paths.LOGS, f"{self.name}.log"), "ab")
            cmd = [paths.engine_python(self.name), self.script] + list(self.args_fn())
            log.info(f"starting {self.name} engine")
            self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            _assign(self.proc)
            self.error = ""
            self.started_at = time.time()

    def ensure(self, wait=True):
        """Start if needed; optionally block until healthy. Raises on failure."""
        self.last_used = time.time()
        if not self.running():
            self.start()
        if not wait:
            return
        deadline = time.time() + self.start_timeout
        while time.time() < deadline:
            h = self.health()
            if h and self.ready_fn(h):
                return
            if h and h.get("error"):
                self.error = h["error"]
                raise RuntimeError(f"{self.name}: {h['error']}")
            if not self.running():
                self.error = f"{self.name} exited (see data/logs/{self.name}.log)"
                raise RuntimeError(self.error)
            time.sleep(1.0)
        raise RuntimeError(f"{self.name} did not become ready in time")

    def stop(self):
        with self.lock:
            p = self.proc
            self.proc = None
            if p and p.poll() is None:
                log.info(f"stopping {self.name} engine")
                p.terminate()
                try:
                    p.wait(10)
                except Exception:
                    p.kill()
