"""Faster drop-in replacements for the slow DITTO pipeline stages.

Upstream's PyTorch path moves every frame GPU -> numpy -> GPU between stages,
launches thousands of small kernels from Python threads that fight over the
GIL, and pastes the face back with full-frame float maths on the CPU. On an
RTX 3060 that gives ~6 fps. These replacements:

  * run LMDM's diffusion loop and the warp network as captured CUDA graphs,
  * give each GPU stage its own CUDA stream so stages overlap,
  * keep tensors on the GPU between warp -> decoder -> paste-back,
  * run the decoder through TensorRT (onnxruntime-gpu + pip TensorRT libs;
    the engine is built once per GPU and cached), falling back to PyTorch,
  * paste the face back on the GPU, only inside the face's bounding box.

Usage (after StreamSDK(...) is constructed):
    accel.install(sdk, decoder_backend="auto", cache_dir=...)
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


class GpuItem:
    """A CUDA tensor plus the event that marks it ready, passed between the
    pipeline threads."""

    __slots__ = ("t", "ev")

    def __init__(self, t, ev):
        self.t = t
        self.ev = ev

    def wait(self):
        self.ev.synchronize()
        return self.t


def _ready(t, stream):
    ev = torch.cuda.Event()
    ev.record(stream)
    return GpuItem(t, ev)


# ---------------------------------------------------------------------------
# 3D grid_sample expressed with a 2D grid_sample. Mathematically identical to
# F.grid_sample(..., mode="bilinear", padding_mode="zeros", align_corners=False)
# on 5D input (TensorRT only implements 4D GridSample). Kept for ONNX export
# experiments; the default warp path runs in PyTorch.


def grid_sample_3d_via_2d(inp, grid):
    n, c, d, h, w = inp.shape
    _, do, ho, wo, _ = grid.shape
    s = F.grid_sample(
        inp.reshape(n, c * d, h, w),
        grid[..., :2].reshape(n, do * ho, wo, 2),
        mode="bilinear", padding_mode="zeros", align_corners=False,
    ).reshape(n, c, d, do * ho * wo)
    iz = ((grid[..., 2] + 1) * d - 1) / 2
    iz = iz.reshape(n, 1, 1, do * ho * wo)
    dz = torch.arange(d, device=inp.device, dtype=inp.dtype).view(1, 1, d, 1)
    wz = torch.clamp(1 - torch.abs(iz - dz), min=0)
    return (s * wz).sum(2).reshape(n, c, do, ho, wo)


# ---------------------------------------------------------------------------


class GraphedWarp:
    """Warp network as a CUDA graph on its own stream. Returns a GpuItem with
    a (1, 256, 64, 64) fp32 tensor."""

    def __init__(self, warp_f3d, use_graph=True):
        self.model = warp_f3d.warp_net.model
        self.stream = torch.cuda.Stream()
        self.use_graph = use_graph
        self.graph = None
        self._fs_src = None
        self.s_fs = None
        self.s_xs = torch.zeros((1, 21, 3), device="cuda")
        self.s_xd = torch.zeros((1, 21, 3), device="cuda")

    def _forward(self):
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
            return self.model(self.s_fs, self.s_xs, self.s_xd).float()

    def _capture(self):
        for _ in range(2):
            self._forward()
        self.stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream, capture_error_mode="thread_local"):
            self.s_out = self._forward()
        self.graph = g

    def __call__(self, f_s, x_s, x_d):
        with torch.cuda.stream(self.stream):
            if self._fs_src is not f_s:
                src = torch.from_numpy(np.ascontiguousarray(f_s))
                if self.s_fs is None or self.s_fs.shape != src.shape:
                    self.s_fs = torch.empty(src.shape, device="cuda")
                    self.graph = None
                self.s_fs.copy_(src)
                self._fs_src = f_s
            self.s_xs.copy_(torch.from_numpy(x_s))
            self.s_xd.copy_(torch.from_numpy(x_d))
            if self.use_graph:
                if self.graph is None:
                    try:
                        self._capture()
                    except Exception as e:
                        print(f"[accel] warp graph capture failed ({e}); eager warp", flush=True)
                        self.use_graph = False
                if self.graph is not None:
                    self.graph.replay()
                    out = self.s_out.clone()
                    return _ready(out, self.stream)
            return _ready(self._forward(), self.stream)


class TorchDecoder:
    def __init__(self, decode_f3d):
        self.model = decode_f3d.decoder.model
        self.stream = torch.cuda.Stream()

    def __call__(self, item):
        x = item.wait() if isinstance(item, GpuItem) else torch.from_numpy(item).cuda()
        with torch.cuda.stream(self.stream):
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
                pred = self.model(x).float()
            return _ready(pred, self.stream)  # (1, 3, 512, 512) in [0, 1]


def tensorrt_libs_dir():
    try:
        import tensorrt_libs  # pip: tensorrt-cu12-libs
        return os.path.dirname(tensorrt_libs.__file__)
    except Exception:
        return ""


def tensorrt_available():
    import onnxruntime as ort
    return bool(tensorrt_libs_dir()) and "TensorrtExecutionProvider" in ort.get_available_providers()


def export_decoder_onnx(decode_f3d, path):
    model = decode_f3d.decoder.model.float().eval()
    x = torch.randn(1, 256, 64, 64, device="cuda")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    import warnings
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (x,), tmp, input_names=["feature"], output_names=["output"],
                          opset_version=17, dynamo=False)
    os.replace(tmp, path)


class TrtDecoder:
    """SPADE decoder through onnxruntime's TensorRT EP (fp16). The engine is
    built on first use for this GPU and cached on disk (about a minute)."""

    def __init__(self, decode_f3d, cache_dir):
        import onnxruntime as ort
        libdir = tensorrt_libs_dir()
        if libdir:
            os.environ["PATH"] = libdir + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(libdir)
            except Exception:
                pass
        os.makedirs(cache_dir, exist_ok=True)
        onnx_path = os.path.join(cache_dir, "decoder.onnx")
        if not os.path.exists(onnx_path):
            export_decoder_onnx(decode_f3d, onnx_path)
        opts = {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": cache_dir,
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": cache_dir,
        }
        t0 = time.time()
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(
            onnx_path, sess_options=so,
            providers=[("TensorrtExecutionProvider", opts), "CUDAExecutionProvider"],
        )
        if self.sess.get_providers()[0] != "TensorrtExecutionProvider":
            raise RuntimeError("TensorRT EP not active")
        self.lock = threading.Lock()
        print(f"[accel] TensorRT decoder ready in {time.time() - t0:.1f}s", flush=True)

    def __call__(self, item):
        x = item.wait() if isinstance(item, GpuItem) else torch.from_numpy(item).cuda()
        x = x.contiguous()
        out = torch.empty((1, 3, 512, 512), dtype=torch.float32, device="cuda")
        with self.lock:
            b = self.sess.io_binding()
            b.bind_input("feature", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
            b.bind_output("output", "cuda", 0, np.float32, tuple(out.shape), out.data_ptr())
            self.sess.run_with_iobinding(b)
            b.synchronize_outputs()
        return out  # ready: the host waited for TensorRT


class GpuPutBack:
    """Pastes the 512x512 render into the source frame on the GPU, inside the
    face's bounding box only, and returns the full frame as HxWx3 uint8."""

    def __init__(self, putback):
        self.mask = torch.from_numpy(np.ascontiguousarray(putback.mask_ori_float, dtype=np.float32)).cuda()[None, None]
        self.stream = torch.cuda.Stream()
        self._frame_src = None
        self._frame = None
        self._key = None

    def _prepare(self, h, w, M):
        corners = np.array([[0, 0, 1], [512, 0, 1], [0, 512, 1], [512, 512, 1]], dtype=np.float64)
        pts = corners @ M[:2, :].T
        x0 = max(int(np.floor(pts[:, 0].min())) - 2, 0)
        y0 = max(int(np.floor(pts[:, 1].min())) - 2, 0)
        x1 = min(int(np.ceil(pts[:, 0].max())) + 2, w)
        y1 = min(int(np.ceil(pts[:, 1].max())) + 2, h)
        # destination pixel (x, y) samples source pixel inv(M) @ (x, y, 1)  (cv2.warpAffine semantics)
        A = np.vstack([M[:2, :], [0, 0, 1]]).astype(np.float64)
        Ainv = np.linalg.inv(A)
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        sx = Ainv[0, 0] * xs + Ainv[0, 1] * ys + Ainv[0, 2]
        sy = Ainv[1, 0] * xs + Ainv[1, 1] * ys + Ainv[1, 2]
        grid = np.stack([(2 * sx + 1) / 512 - 1, (2 * sy + 1) / 512 - 1], -1)[None].astype(np.float32)
        self.grid = torch.from_numpy(grid).cuda()
        m = F.grid_sample(self.mask, self.grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        self.m = m[0].clamp(0, 1)  # (1, rh, rw)
        self.roi = (x0, y0, x1, y1)

    def __call__(self, frame_rgb, render, M_c2o):
        with torch.cuda.stream(self.stream):
            if isinstance(render, GpuItem):
                render = render.wait()
            elif not torch.is_tensor(render):  # numpy HxWx3 0..255
                render = torch.from_numpy(np.ascontiguousarray(render)).cuda().permute(2, 0, 1)[None].float() / 255.0
            h, w = frame_rgb.shape[:2]
            if self._frame_src is not frame_rgb:
                self._frame = torch.from_numpy(np.ascontiguousarray(frame_rgb)).cuda().permute(2, 0, 1).float()
                self._frame_src = frame_rgb
            key = (h, w, M_c2o.tobytes())
            if key != self._key:
                self._prepare(h, w, M_c2o)
                self._key = key
            x0, y0, x1, y1 = self.roi
            warped = F.grid_sample(render.float(), self.grid, mode="bilinear", padding_mode="zeros",
                                   align_corners=False)[0] * 255.0
            out = self._frame.clone()
            roi = out[:, y0:y1, x0:x1]
            out[:, y0:y1, x0:x1] = roi + (warped - roi) * self.m
            res = out.clamp_(0, 255).round_().to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        return res


class GraphedDDIM:
    """Runs LMDM's whole DDIM sampling loop as one captured CUDA graph.

    Upstream launches thousands of tiny kernels per clip from Python (about
    40 ms per diffusion step on an RTX 3060, mostly launch overhead and GIL
    contention with the other pipeline threads). Replaying a graph removes
    that overhead; the maths is unchanged."""

    def __init__(self, lmdm_module):
        self.m = lmdm_module
        self.orig = lmdm_module.ddim_sample
        self.graph = None
        self.key = None
        self.lock = threading.Lock()
        self.stream = torch.cuda.Stream()

    def _capture(self, kp_cond, aud_cond, steps):
        m = self.m
        m.setup(steps)
        self.static_kp = kp_cond.clone()
        self.static_aud = aud_cond.clone()
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                self.orig(self.static_kp, self.static_aud, steps)
        self.stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(g, stream=self.stream, capture_error_mode="thread_local"):
            self.static_out = self.orig(self.static_kp, self.static_aud, steps)
        self.graph = g
        self.key = (tuple(kp_cond.shape), tuple(aud_cond.shape), steps)

    def __call__(self, kp_cond, aud_cond, sampling_timesteps):
        with self.lock:
            key = (tuple(kp_cond.shape), tuple(aud_cond.shape), sampling_timesteps)
            torch.cuda.current_stream().synchronize()
            if self.graph is None or key != self.key:
                try:
                    self._capture(kp_cond, aud_cond, sampling_timesteps)
                except Exception as e:
                    print(f"[accel] LMDM graph capture failed ({e}); eager LMDM", flush=True)
                    self.m.ddim_sample = self.orig
                    return self.orig(kp_cond, aud_cond, sampling_timesteps)
            with torch.cuda.stream(self.stream):
                self.static_kp.copy_(kp_cond)
                self.static_aud.copy_(aud_cond)
                self.graph.replay()
                out = self.static_out.clone()
            self.stream.synchronize()
            return out

    def warmup(self, kp_dim, seq_frames, aud_dim, steps):
        kp = torch.zeros((1, kp_dim), device="cuda")
        aud = torch.zeros((1, seq_frames, aud_dim), device="cuda")
        self(kp, aud, steps)


_GRID_CACHE = {}


def _make_coordinate_grid_gpu(spatial_size, ref, **kwargs):
    """Same result as upstream make_coordinate_grid, but built on the target
    device and cached, so the warp network has no CPU->GPU copies (required
    for CUDA graph capture)."""
    d, h, w = spatial_size
    key = (d, h, w, ref.dtype, ref.device)
    g = _GRID_CACHE.get(key)
    if g is None:
        x = torch.arange(w, device=ref.device).to(ref.dtype)
        y = torch.arange(h, device=ref.device).to(ref.dtype)
        z = torch.arange(d, device=ref.device).to(ref.dtype)
        x = 2 * (x / (w - 1)) - 1
        y = 2 * (y / (h - 1)) - 1
        z = 2 * (z / (d - 1)) - 1
        yy = y.view(1, -1, 1).repeat(d, 1, w)
        xx = x.view(1, 1, -1).repeat(d, h, 1)
        zz = z.view(-1, 1, 1).repeat(1, h, w)
        g = torch.cat([xx.unsqueeze_(3), yy.unsqueeze_(3), zz.unsqueeze_(3)], 3)
        _GRID_CACHE[key] = g
    return g


def _heatmap_repr_gpu(self, feature, kp_driving, kp_source):
    """DenseMotionNetwork.create_heatmap_representations without the CPU
    zeros tensor (same output)."""
    from core.models.modules.util import kp2gaussian
    spatial_size = feature.shape[3:]
    gaussian_driving = kp2gaussian(kp_driving, spatial_size=spatial_size, kp_variance=0.01)
    gaussian_source = kp2gaussian(kp_source, spatial_size=spatial_size, kp_variance=0.01)
    heatmap = gaussian_driving - gaussian_source
    zeros = torch.zeros((heatmap.shape[0], 1) + tuple(spatial_size), dtype=heatmap.dtype, device=heatmap.device)
    heatmap = torch.cat([zeros, heatmap], dim=1)
    return heatmap.unsqueeze(2)


def _patch_for_graphs():
    from core.models.modules import util, dense_motion
    util.make_coordinate_grid = _make_coordinate_grid_gpu
    dense_motion.make_coordinate_grid = _make_coordinate_grid_gpu
    dense_motion.DenseMotionNetwork.create_heatmap_representations = _heatmap_repr_gpu


class WarpDecode:
    """Warp + decode in one pipeline stage. Running them in separate threads
    makes PyTorch and TensorRT contend for the GPU (about 105 ms per frame on
    an RTX 3060 versus 58 ms when run back to back)."""

    def __init__(self, warp, decoder):
        self.warp = warp
        self.decoder = decoder

    def __call__(self, f_s, x_s, x_d):
        return self.decoder(self.warp(f_s, x_s, x_d))


def _passthrough(x):
    return x


def install(sdk, decoder_backend="auto", cache_dir=None, log=print, warmup_steps=50):
    """Swap the slow stages of a constructed StreamSDK. Returns the decoder
    backend actually used ("tensorrt" or "pytorch")."""
    torch.backends.cudnn.benchmark = True
    _patch_for_graphs()
    warp = GraphedWarp(sdk.warp_f3d)
    used = "pytorch"
    decoder = None
    if decoder_backend in ("auto", "tensorrt") and tensorrt_available():
        cdir = cache_dir or os.path.join(HERE, "trt_cache")
        if not (os.path.isdir(cdir) and any(f.endswith(".engine") for f in os.listdir(cdir))):
            log("optimizing the face decoder for this GPU with TensorRT (one time, 1-3 minutes)")
        try:
            decoder = TrtDecoder(sdk.decode_f3d, cdir)
            used = "tensorrt"
        except Exception as e:  # fall back, never fail the avatar
            log(f"[accel] TensorRT decoder unavailable ({type(e).__name__}: {e}); using PyTorch")
    if decoder is None:
        decoder = TorchDecoder(sdk.decode_f3d)
    sdk.warp_f3d = WarpDecode(warp, decoder)
    sdk.decode_f3d = _passthrough
    sdk.putback = GpuPutBack(sdk.putback)
    lm = sdk.audio2motion.lmdm
    if getattr(lm, "model_type", "") == "pytorch":
        g = GraphedDDIM(lm.model)
        lm.model.ddim_sample = g
        try:
            g.warmup(lm.motion_feat_dim, lm.seq_frames, lm.audio_feat_dim, warmup_steps)
        except Exception as e:
            log(f"[accel] LMDM graph warmup failed: {e}")
    return used
