"""GPU memory: the graphics card's state, and the memory-saver mode that
leaves room for a language model running on this computer (Ollama, LM Studio).

Saver mode trades a little speed for about 2 GB of GPU memory:
  * Kokoro speaks from the processor (CPU) instead of the graphics card;
  * the avatar's audio analysis (HuBERT, ~1.4 GB) runs on the CPU, which adds
    about half a second before each clip;
  * OmniVoice (~3 GB) unloads after 2 idle minutes instead of 30.
"""
from __future__ import annotations

import ipaddress
import socket
import subprocess
from urllib.parse import urlparse

from . import config


def info() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
        name, used, total, util, drv = [x.strip() for x in out.splitlines()[0].split(",")]
        return {"name": name, "used_mb": int(used), "total_mb": int(total), "util": int(util), "driver": drv}
    except Exception:
        return None


def _is_this_pc(host: str) -> bool:
    host = (host or "").strip("[]").lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0", socket.gethostname().lower()):
        return True
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback:
            return True
        return host in socket.gethostbyname_ex(socket.gethostname())[2]
    except ValueError:
        return False
    except OSError:
        return False


def llm_is_local() -> bool:
    """Does the default language model run on this computer (sharing the GPU)?"""
    llm = config.section("llm", default={}) or {}
    presets = llm.get("presets") or []
    p = next((p for p in presets if p.get("name") == llm.get("active")), None) or (presets[0] if presets else {})
    return _is_this_pc(urlparse(p.get("base_url", "")).hostname or "")


def saver() -> bool:
    """Is the GPU memory saver on? 'auto' = on when the language model is local."""
    v = str(config.section("gpu", "save_memory", default="auto")).lower()
    if v in ("true", "on", "1", "yes"):
        return True
    if v in ("false", "off", "0", "no"):
        return False
    return llm_is_local()


def kokoro_device(cfg: dict) -> str:
    return "cpu" if saver() else (cfg.get("device") or "cuda")
