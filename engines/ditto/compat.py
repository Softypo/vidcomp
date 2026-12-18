"""Make the pinned upstream DITTO source run without TensorRT or a C compiler.

Imported before any upstream module. It:
  * puts the upstream source (./src) on sys.path,
  * loads torch first so onnxruntime-gpu can use the CUDA/cuDNN DLLs that ship
    inside the torch wheel (no system CUDA toolkit or cuDNN install needed),
  * replaces the Cython blend extension (needs MSVC at runtime) with numpy.
"""
from __future__ import annotations

import os
import sys
import types

# quiet the INFO chatter of MediaPipe/LiteRT and TensorFlow-lite in the logs
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402,F401  (loads cudart/cublas/cudnn DLLs)

try:
    import onnxruntime as ort  # noqa: E402
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
    ort.set_default_logger_severity(3)  # errors only
except Exception as e:  # pragma: no cover
    print(f"[compat] onnxruntime preload failed: {e}", flush=True)


# GPU memory: upstream opens every ONNX model on CUDA with default options,
# whose memory arena grows in powers of two and whose cuDNN search reserves big
# workspaces. The face detector and landmark models only run once per avatar
# image (the result is cached), so they run on the CPU; the rest keep CUDA with
# lean settings. Saves GPU memory for a local language model.
_CPU_ONLY = ("det_10g", "2d106det", "landmark203")
_CUDA_LEAN = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC",
              "cudnn_conv_use_max_workspace": "0"}

try:
    _OrigSession = ort.InferenceSession

    class _LeanSession(_OrigSession):
        def __init__(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
            name = os.path.basename(str(path_or_bytes)) if isinstance(path_or_bytes, (str, os.PathLike)) else ""
            if providers:
                if any(k in name for k in _CPU_ONLY):
                    providers = ["CPUExecutionProvider"]
                else:
                    lean = []
                    for p in providers:
                        if p == "CUDAExecutionProvider":
                            p = ("CUDAExecutionProvider", dict(_CUDA_LEAN))
                        elif isinstance(p, tuple) and p[0] == "CUDAExecutionProvider":
                            p = (p[0], {**_CUDA_LEAN, **(p[1] or {})})
                        lean.append(p)
                    providers = lean
            super().__init__(path_or_bytes, sess_options, providers, provider_options, **kw)

    ort.InferenceSession = _LeanSession
except Exception as e:  # pragma: no cover
    print(f"[compat] could not tune onnxruntime sessions: {e}", flush=True)


def blend_images_cy(mask_warped, frame_warped, frame_rgb, result):
    """numpy port of core/utils/blend/blend_impl.c (same maths, no compiler)."""
    m = mask_warped[..., None].astype(np.float32, copy=False)
    out = frame_warped * m
    out += frame_rgb.astype(np.float32) * (1.0 - m)
    np.clip(out, 0, 255, out=out)
    result[...] = out.astype(np.uint8)


_blend = types.ModuleType("core.utils.blend")
_blend.blend_images_cy = blend_images_cy
sys.modules["core.utils.blend"] = _blend
