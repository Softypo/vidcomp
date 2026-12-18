"""Entry point: python -m vidcomp"""
from __future__ import annotations

import argparse
import socket
import threading
import time
import webbrowser

from . import paths  # noqa: F401  (sets HF_HOME before anything downloads)
from . import log as logmod


def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return ""


def _cleanup():
    """Remove leftovers from earlier runs (recordings, uploads, voice tests)."""
    import os
    import shutil
    cutoff = time.time() - 3600
    for d in (paths.TMP, os.path.join(paths.TURNS, "_tests")):
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            p = os.path.join(d, name)
            try:
                if os.path.getmtime(p) < cutoff:
                    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            except OSError:
                pass


def main():
    ap = argparse.ArgumentParser(prog="vidcomp")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    log = logmod.setup()
    _cleanup()
    from . import avatars, config, stt
    cfg = config.load()
    avatars.ensure_default()
    avatars.start_background()
    def preload():
        try:
            stt.preload()
        except Exception as e:
            log.error(f"speech recognition failed to load: {e}")
        from . import characters, gpu, llm, tts
        if any(c.get("tts_engine") == "kokoro" for c in characters.all()):
            try:
                tts.get("kokoro").preload(tts.engine_cfg("kokoro"))
            except Exception as e:
                log.error(f"Kokoro failed to load: {e}")
        if gpu.saver():
            log.info("GPU memory saver on (the language model runs on this computer): Kokoro and the avatar's "
                     "audio analysis use the processor")
        # load the language model last, once the avatar renderer holds its GPU memory
        deadline = time.time() + 1800
        while time.time() < deadline:
            s = avatars.status()
            if s.get("ready") or s.get("error"):
                break
            time.sleep(2)
        llm.prepare()

    threading.Thread(target=preload, daemon=True).start()

    host = cfg["server"].get("host", "0.0.0.0")
    port = int(cfg["server"].get("port", 8900))
    url = f"http://localhost:{port}"
    lan = _lan_ip()
    log.info("=" * 60)
    log.info(f"vidcomp is starting: open {url}")
    if host == "0.0.0.0" and lan:
        log.info(f"other devices on your network: http://{lan}:{port}  (login: {cfg['auth'].get('username')})")
    log.info("the avatar renderer needs a minute to load; the page shows its progress")
    log.info("=" * 60)
    if cfg["server"].get("open_browser", True) and not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(2), webbrowser.open(url)), daemon=True).start()

    import uvicorn
    from .server import app
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
