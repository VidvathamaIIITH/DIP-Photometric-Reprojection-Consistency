"""The five degradations of the proposal, applied at native resolution in approximately linear intensity (sRGB EOTF),
seeded per (pair, degradation, level, view, seed). Input/output: RGB uint8."""
import zlib
import numpy as np
import cv2
from . import config as C
from .imaging import u8_to_lin, lin_to_u8


def rng_for(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF)


def exposure_direction(pair_id, seed):
    """Over- or under-exposure, drawn once per (pair, seed) so both views of a pair share the camera setting."""
    return "over" if rng_for("expdir", pair_id, seed).random() < 0.5 else "under"


def motion_kernel(length, angle_deg, ss=8):
    """Anti-aliased linear motion kernel: a line drawn on an ss-times supersampled grid, area-downsampled, normalised."""
    k = int(np.ceil(length))                     # kernel support: odd integer >= length (length may be fractional)
    k = k if k % 2 == 1 else k + 1
    big = np.zeros((k * ss, k * ss), np.float32)
    c = (k * ss - 1) / 2.0
    dx = np.cos(np.deg2rad(angle_deg)) * (length * ss - 1) / 2.0
    dy = np.sin(np.deg2rad(angle_deg)) * (length * ss - 1) / 2.0
    cv2.line(big, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, thickness=ss)
    ker = cv2.resize(big, (k, k), interpolation=cv2.INTER_AREA)
    return ker / ker.sum()


def degrade(img_u8, kind, level, rng, depth_filled=None, exp_dir="over"):
    """Returns (degraded uint8, meta dict)."""
    lin = u8_to_lin(img_u8)
    meta = {}
    if kind == "exposure":
        ev = C.EXPOSURE_EV[level] * (1 if exp_dir == "over" else -1)
        out = np.clip(lin * 2.0 ** ev, 0, 1)                    # gain + clipping; 8-bit quantisation below
        meta = dict(ev=ev)
    elif kind == "noise":
        out = lin + rng.normal(0, C.NOISE_SIGMA[level], lin.shape)
    elif kind == "motion_blur":
        L = max(3, int(round(C.BLUR_LEN_640[level] * img_u8.shape[1] / 640.0)))
        ang = float(rng.uniform(0, 180))
        out = cv2.filter2D(lin.astype(np.float32), -1, motion_kernel(L, ang), borderType=cv2.BORDER_REFLECT).astype(np.float64)
        meta = dict(length=L, angle=round(ang, 2))
    elif kind == "low_light":
        x = np.clip(lin * C.LOWLIGHT_SCALE[level], 0, None)
        out = rng.poisson(x * C.LOWLIGHT_FULL_WELL) / C.LOWLIGHT_FULL_WELL + rng.normal(0, C.LOWLIGHT_READ, lin.shape)
    elif kind == "haze":
        assert depth_filled is not None
        tmap = np.exp(-C.HAZE_BETA[level] * depth_filled.astype(np.float64))[..., None]
        out = lin * tmap + C.HAZE_AIRLIGHT * (1 - tmap)          # I = J t + A (1 - t)
        meta = dict(t_median=float(np.median(tmap)))
    else:
        raise ValueError(kind)
    return lin_to_u8(out), meta
