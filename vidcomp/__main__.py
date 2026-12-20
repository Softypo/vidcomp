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
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--https", action="store_true", help="https with a self-signed certificate (for phones)")
    mode.add_argument("--http", action="store_true", help="plain http")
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
    https = args.https or (not args.http and bool(cfg["server"].get("https", False)))
    lan = _lan_ip()
    cert = None
    if https:
        try:
            from . import tls
            cert = tls.ensure(lan)
        except Exception as e:
            log.error(f"could not set up https ({e}); starting in http mode. Running install.bat again may fix it.")
            https = False
    # https mode: this computer gets plain http on its own port, so its browser shows no certificate
    # warning (browsers allow the microphone on localhost without https)
    local_port = int(cfg["server"].get("local_port") or 0) or port + 1
    url = f"http://localhost:{local_port if https else port}"
    log.info("=" * 60)
    log.info(f"vidcomp is starting ({'https' if https else 'http'} mode): open {url}")
    if host == "0.0.0.0" and lan:
        log.info(f"other devices on your network: {'https' if https else 'http'}://{lan}:{port}"
                 f"  (settings login: {cfg['auth'].get('username')})")
        if https:
            log.info(f"  they warn about the certificate the first time; to trust it, install "
                     f"https://{lan}:{port}/ca.crt on the device (see the README)")
    log.info("the avatar renderer needs a minute to load; the page shows its progress")
    log.info("=" * 60)
    if cfg["server"].get("open_browser", True) and not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(2), webbrowser.open(url)), daemon=True).start()

    import asyncio
    import uvicorn
    from .server import app
    if not https:
        uvicorn.run(app, host=host, port=port, log_level="warning")
        return
    servers = [uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning",
                                             ssl_certfile=cert[0], ssl_keyfile=cert[1]))]
    if host != "127.0.0.1" or local_port != port:
        servers.append(uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=local_port, log_level="warning")))
    # the server's TLS context must be the standard library's: truststore (see __init__) replaces it with
    # one made for outgoing connections, which cannot serve
    try:
        import truststore
        truststore.extract_from_ssl()
        try:
            servers[0].config.load()
        finally:
            truststore.inject_into_ssl()
    except ImportError:
        pass

    async def serve():
        async def link():       # Ctrl+C reaches one server's signal handler: stop them all
            while not any(s.should_exit for s in servers):
                await asyncio.sleep(0.2)
            for s in servers:
                s.should_exit = True
        await asyncio.gather(*(s.serve() for s in servers), link())
    asyncio.run(serve())


if __name__ == "__main__":
    main()
