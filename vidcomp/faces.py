"""Find the face in an avatar picture.

Uses deepghs' anime face detector (YOLOv8, MIT licence), which also finds
real faces in photos and paintings, on the processor with onnxruntime
(about 0.1 s). It finds anime and cartoon faces where OpenCV's classic
detector, which the renderers fall back to, finds none or mistakes a
chest or a pattern for a face.
"""
from __future__ import annotations

import hashlib
import os
import threading

import numpy as np

from . import paths
from .log import log

REPO = "deepghs/anime_face_detection"
REVISION = "784dc4c0bb692351ddcdbe6131a050b17d3025d5"
FILE = "face_detect_v1.4_s/model.onnx"
SHA256 = "403b5bc93b6ff789b7d183418df4a1364049bac00c24acd927604a7ff6891483"
THRESHOLD = 0.307            # the model's own best-F1 threshold (threshold.json)
SIZE = 640
DIR = os.path.join(paths.MODELS, "face_detect")
MODEL = os.path.join(DIR, "face_detect_v1.4_s.onnx")

_lock = threading.Lock()
_session = None


def download() -> bool:
    """Fetch the model (44 MB) if it is missing. True when it is there."""
    if os.path.isfile(MODEL):
        return True
    from huggingface_hub import hf_hub_download
    os.makedirs(DIR, exist_ok=True)
    p = hf_hub_download(REPO, FILE, revision=REVISION, local_dir=os.path.join(DIR, "dl"))
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        os.remove(p)
        raise RuntimeError("the face detection model download is corrupted (checksum mismatch)")
    os.replace(p, MODEL)
    return True


def _sess():
    global _session
    if _session is None:
        import onnxruntime as ort
        download()
        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        _session = ort.InferenceSession(MODEL, o, providers=["CPUExecutionProvider"])
    return _session


def find(image_path: str) -> list[int] | None:
    """[x, y, w, h] of the main face, or None (none found, or no model)."""
    from PIL import Image, ImageOps
    try:
        with _lock:
            sess = _sess()
            img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
            w, h = img.size
            s = SIZE / max(w, h)
            nw, nh = max(1, round(w * s)), max(1, round(h * s))
            canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
            canvas.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
            x = np.asarray(canvas, np.float32).transpose(2, 0, 1)[None] / 255
            out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]      # (5, anchors): cx, cy, w, h, score
    except Exception as e:
        log.warning(f"face detection unavailable ({e}); the renderer will look for the face itself")
        return None
    keep = out[4] > THRESHOLD
    if not keep.any():
        return None
    boxes, scores = out[:4, keep].T / s, out[4, keep]
    # the main face: the biggest of the confident ones
    good = scores >= scores.max() * 0.7
    cx, cy, bw, bh = max(boxes[good], key=lambda b: b[2] * b[3])
    return [int(round(cx - bw / 2)), int(round(cy - bh / 2)), int(round(bw)), int(round(bh))]
