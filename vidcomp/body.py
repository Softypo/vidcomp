"""Body movement: a looping background video of the avatar picture with slow
breathing (chest and shoulders rise) and a slight sway of the arms, made with
a smooth warp of the picture itself, no model.

The face renderers (DITTO, FlashHead) only change the head area of the
picture. vidcomp plays this loop under their videos and masks those to the
area they change, so the two stay aligned: the warp is exactly zero inside
that area and fades in away from it.

build() writes two files for an avatar and a renderer:
  body_<engine>.mp4   the loop (same size as the picture, 25 fps)
  mask_<engine>.png   where the renderer's videos show (white, alpha = coverage)
"""
from __future__ import annotations

import math
import os
import subprocess

import numpy as np

FPS = 25
LOOP_SECONDS = 10        # two breaths; the arms sway once
LOW = 256                # long side of the working resolution for masks
VERSION = 1              # bump to rebuild every loop after a change here
# 250 frames: one keyframe per loop (the default keyframe distance)
X264 = ["-crf", "18"]


def _ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _frames(path: str, w: int, h: int, as_float: bool = True) -> np.ndarray:
    """All frames of a video, scaled to w x h, as float32 (or uint8) (n, h, w, 3)."""
    out = subprocess.run([_ffmpeg(), "-loglevel", "error", "-i", path, "-vf", f"scale={w}:{h}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    v = np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)
    return v.astype(np.float32) if as_float else v


def _dilate(m, px: int):
    from PIL import ImageFilter
    while px > 0:              # MaxFilter sizes are odd and small: repeat
        k = min(px, 7)
        m = m.filter(ImageFilter.MaxFilter(2 * k + 1))
        px -= k
    return m


def _fill_spans(b: np.ndarray) -> np.ndarray:
    """Fill each row and each column between its first and last set pixel
    (closes the gaps between hair strands, the eyes and so on)."""
    out = b.copy()
    for arr in (out, out.T):
        rows = np.flatnonzero(arr.any(1))
        for r in rows:
            c = np.flatnonzero(arr[r])
            arr[r, c[0]:c[-1] + 1] = True
    return out


def changed_area(image, idle_video: str | None, region=None) -> np.ndarray:
    """Boolean map (low resolution) of where the renderer changes the picture:
    the renderer's own region if it reports one (FlashHead's square), else the
    pixels its idle loop moves (DITTO: head and hair)."""
    from PIL import Image, ImageFilter
    W, H = image.size
    s = LOW / max(W, H)
    w, h = max(8, round(W * s)), max(8, round(H * s))
    if region:
        x, y, rw, rh = region
        b = np.zeros((h, w), bool)
        b[int(y * s):math.ceil((y + rh) * s), int(x * s):math.ceil((x + rw) * s)] = True
        return b
    still = np.asarray(image.resize((w, h), Image.BOX), np.float32)
    f = _frames(idle_video, w, h)
    d = np.abs(f - still).mean(-1).max(0)
    d = np.asarray(Image.fromarray(np.clip(d, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)))
    b = d > 22
    # drop specks (compression noise): keep pixels with enough set neighbours
    nb = np.asarray(Image.fromarray(b.astype(np.uint8) * 255).filter(ImageFilter.BoxBlur(2)))
    return _fill_spans(b & (nb > 90))


def _masks(changed: np.ndarray, size: tuple[int, int], tight: bool = False):
    """(overlay alpha, warp weight) from the changed-area map. The overlay
    covers the changed area plus a margin, with a soft edge; the warp is
    exactly zero under the overlay and eases in further out.
    tight: the area is a face area the user drew, so it is where the face
    renderer shows, not an estimate: the body moves from right outside the
    overlay, easing in over a short band (an estimated area keeps a wide
    still band around it, in case the renderer moves more than it found)."""
    from PIL import Image, ImageFilter
    m = Image.fromarray(changed.astype(np.uint8) * 255)
    margin = max(2, round(0.03 * LOW))
    over = _dilate(m, margin).filter(ImageFilter.GaussianBlur(margin * 0.6))
    # distance from the overlay's outer edge, in steps of `step` pixels, eased 0..1
    zone = _dilate(m, margin if tight else margin * 3)
    step, n = (1, max(4, round(0.04 * LOW))) if tight else (2, max(4, round(0.07 * LOW / 2)))
    level = np.zeros(changed.shape, np.float32)
    cur = zone
    for _ in range(n):
        level += (np.asarray(cur) == 0)
        cur = _dilate(cur, step)
    t = level / n
    free = t * t * (3 - 2 * t)
    free = np.asarray(Image.fromarray((free * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1)), np.float32) / 255
    free[np.asarray(zone) > 0] = 0
    weight = np.asarray(Image.fromarray((free * 255).astype(np.uint8)).resize(size, Image.BILINEAR), np.float32) / 255
    return over, weight


def _geometry(face, changed: np.ndarray, size):
    """Face centre x, chin y and face size in picture pixels."""
    W, H = size
    if face:
        x, y, fw, fh = face
        return x + fw / 2, y + fh * 1.05, float(fw)
    s = max(W, H) / LOW
    ys, xs = np.nonzero(changed)
    if len(xs) == 0:
        return W / 2, H * 0.3, W * 0.15
    x0, x1, y0, y1 = xs.min() * s, xs.max() * s, ys.min() * s, ys.max() * s
    return (x0 + x1) / 2, y1 - (y1 - y0) * 0.1, (x1 - x0) * 0.55


def _band(v, a, b, c, d):
    """0 below a, eases to 1 at b, stays 1 to c, eases back to 0 at d."""
    up = np.clip((v - a) / max(b - a, 1e-6), 0, 1)
    down = np.clip((d - v) / max(d - c, 1e-6), 0, 1)
    up, down = up * up * (3 - 2 * up), down * down * (3 - 2 * down)
    return up * down


def _fields(size, cx, chin, fw):
    """Static displacement bases (pixels per unit of motion), each (2, H, W):
    breathing, left arm, right arm. Body proportions in face sizes (fw):
    shoulders half a face below the chin and 1.5 wide either side, chest
    to about 2.5 below the chin, hands about 3.5 below the shoulders."""
    W, H = size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sy = chin + 0.5 * fw                                   # shoulder line
    # breathing: the chest rises and widens a little; nothing below the waist
    torso = np.exp(-((xx - cx) / (1.4 * fw)) ** 2) * _band(yy, chin, sy + 0.6 * fw, chin + 2.3 * fw, chin + 3.8 * fw)
    rel = np.clip((xx - cx) / (1.4 * fw), -1.5, 1.5)
    breath = np.stack([0.3 * rel * torso, -torso])
    for side in (-1, 1):                                   # the shoulders rise with it
        sh = np.exp(-(((xx - cx - side * 1.4 * fw) / (0.8 * fw)) ** 2 + ((yy - sy) / (0.7 * fw)) ** 2))
        breath[1] -= 0.7 * sh
    # arms: a slight turn about each shoulder, along the side of the body, down to the hands
    arms = []
    for side in (-1, 1):
        px = cx + side * 1.4 * fw
        reach = np.exp(-((xx - (px + side * 0.15 * fw)) / (0.8 * fw)) ** 2) * _band(yy, sy, sy + 1.0 * fw, sy + 3.0 * fw, sy + 4.2 * fw)
        arms.append(np.stack([-(yy - sy) * reach, (xx - px) * reach * 0.3]))
    return breath, arms[0], arms[1]


def _motion(i: int, n: int):
    """Breath (0..1) and the two arm angles (radians per unit) for frame i of n:
    two breaths per loop, the arms sway once."""
    a = 2 * math.pi * i / n
    breath = (1 - math.cos(2 * a)) / 2
    breath = breath ** 1.3                           # linger out, quicker in
    left = math.sin(a + 0.4) + 0.25 * math.sin(2 * a + 1.3)
    right = math.sin(a + 2.2) + 0.25 * math.sin(2 * a + 0.2)
    return breath, left, right


def motion_one_breath(i: int, n: int):
    """One breath and one sway per loop (the AI-over-warp loop is 5 s)."""
    a = 2 * math.pi * i / n
    return ((1 - math.cos(a)) / 2) ** 1.3, math.sin(a + 0.4), math.sin(a + 2.2)


def analyse(img, idle_video: str | None, face=None, region=None, exact: bool = False) -> np.ndarray:
    """The changed-area map for a picture (see changed_area), always
    including the whole head around a found face (the jaw moves more in
    speech than at rest). exact: region is the face area the user drew;
    use just that, so the renderer's video (with its soft edge) covers
    about that rectangle."""
    W, H = img.size
    changed = changed_area(img, idle_video, region)
    if exact and region:
        m = max(2, round(0.03 * LOW))       # the overlay's margin (see _masks): pull the inner edges in by it
        h, w = changed.shape
        ys, xs = np.nonzero(changed)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        changed[:] = False
        changed[y0 + (m if y0 > 0 else 0):y1 - (m if y1 < h else 0), x0 + (m if x0 > 0 else 0):x1 - (m if x1 < w else 0)] = True
        if not changed.any():
            raise ValueError("the face area is too small")
        return changed
    if face:
        x, y, fw, fh = face
        sc = changed.shape[1] / W
        y0, y1 = max(0, int((y - 0.55 * fh) * sc)), math.ceil((y + 1.3 * fh) * sc)
        x0, x1 = max(0, int((x - 0.45 * fw) * sc)), math.ceil((x + 1.45 * fw) * sc)
        changed[y0:y1, x0:x1] = True
    if changed.mean() < 0.003:
        raise ValueError("could not find the area the renderer animates (no face found, and the idle loop barely moves)")
    return changed


def save_mask(changed: np.ndarray, size, path: str):
    """The overlay mask: white, alpha = where the renderer's videos show, at
    the working resolution (the browser scales it)."""
    from PIL import Image
    over, _ = _masks(changed, size)
    rgba = np.zeros(over.size[::-1] + (4,), np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = np.asarray(over)
    Image.fromarray(rgba, "RGBA").save(path + ".tmp.png")
    os.replace(path + ".tmp.png", path)


def warp_frames(img, changed: np.ndarray, face, strength: float, n: int, motion=_motion, tight: bool = False):
    """The picture breathing: n frames (uint8 H x W x 3) of a seamless loop."""
    import torch
    import torch.nn.functional as F
    W, H = img.size
    _, weight = _masks(changed, (W, H), tight)
    cx, chin, fw = _geometry(face, changed, (W, H))
    breath, arm_l, arm_r = _fields((W, H), cx, chin, fw)
    k = float(strength)
    amp_breath = 0.03 * fw * k                # chest rise in pixels at full breath
    amp_arm = 0.008 * k                       # arm turn in radians
    base = [torch.from_numpy((f * weight).astype(np.float32)) for f in (breath * amp_breath, arm_l * amp_arm, arm_r * amp_arm)]
    src = torch.from_numpy(np.asarray(img, np.float32)).permute(2, 0, 1)[None]
    gy, gx = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
    with torch.no_grad():
        for i in range(n):
            b, l, r = motion(i, n)
            d = base[0] * b + base[1] * l + base[2] * r          # (2, H, W): where each pixel moves to
            # sample each output pixel from where it came from (small motions: -d is close enough)
            grid = torch.stack([(gx - d[0]) / (W - 1) * 2 - 1, (gy - d[1]) / (H - 1) * 2 - 1], -1)[None]
            out = F.grid_sample(src, grid, mode="bicubic", padding_mode="border", align_corners=True)
            yield out[0].clamp(0, 255).round().byte().permute(1, 2, 0).contiguous().numpy()


class Encoder:
    """Frames (uint8 H x W x 3) to an H.264 MP4, written to path only when complete.
    lossless: exact RGB frames instead (an .mkv to read back, not to play)."""

    def __init__(self, path: str, w: int, h: int, fps: float = FPS, lossless: bool = False):
        root, ext = os.path.splitext(path)
        self.path, self.tmp = path, root + ".tmp" + ext
        out = (["-c:v", "libx264rgb", "-preset", "veryfast", "-crf", "0", "-pix_fmt", "rgb24"] if lossless else
               ["-vf", f"scale={w // 2 * 2}:{h // 2 * 2}", "-c:v", "libx264", "-preset", "veryfast", *X264,
                "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        self.p = subprocess.Popen([_ffmpeg(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *out, self.tmp], stdin=subprocess.PIPE,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def write(self, frame: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the body loop")
        os.replace(self.tmp, self.path)

    def abort(self):
        self.p.kill()
        try:
            os.remove(self.tmp)
        except OSError:
            pass


def build(image_path: str, idle_video: str, out_video: str, out_mask: str, strength: float = 1.0,
          face=None, region=None, exact: bool = False, log=lambda m: None) -> dict:
    """The simple body loop: the picture warped (no model), 10 s."""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    changed = analyse(img, idle_video, face, region, exact)
    enc = Encoder(out_video, W, H)
    try:
        for f in warp_frames(img, changed, face, strength, FPS * LOOP_SECONDS, tight=exact):
            enc.write(f)
        enc.close()
    except BaseException:
        enc.abort()
        raise
    save_mask(changed, (W, H), out_mask)
    _, weight = _masks(changed, (W, H), exact)
    moved = float((weight > 0.01).mean())
    fw = _geometry(face, changed, (W, H))[2]
    log(f"body loop: face width {fw:.0f} px, {moved:.0%} of the picture moves")
    return {"moved": round(moved, 3), "face_width": round(fw)}
