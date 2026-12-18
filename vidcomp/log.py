"""Tiny logger: console + rotating file + in-memory ring for the admin UI."""
from __future__ import annotations

import collections
import logging
import logging.handlers
import os
import sys
import time

from . import paths

RING = collections.deque(maxlen=500)

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class _RingHandler(logging.Handler):
    def emit(self, record):
        RING.append({"t": time.strftime("%H:%M:%S", time.localtime(record.created)),
                     "level": record.levelname.lower(), "msg": record.getMessage()})


def setup():
    root = logging.getLogger("vidcomp")
    if root.handlers:
        return root
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.handlers.RotatingFileHandler(os.path.join(paths.LOGS, "vidcomp.log"),
                                              maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
    root.addHandler(_RingHandler())
    return root


log = logging.getLogger("vidcomp")
