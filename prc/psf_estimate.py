"""Blind estimation of a linear motion-blur PSF from one degraded image (lectures L17/L18: estimating the
degradation function). A linear motion kernel of length L at angle a has a sinc-shaped transfer function whose
zeros repeat every 1/L cycles/px along the blur direction; in the power cepstrum C = IFFT(log|F|^2) this periodic
pattern becomes a pair of strong negative peaks at offset +-L (cos a, sin a). The image is converted to linear
intensity (the blur was applied there), Hann-windowed, and the cepstral minimum is searched outside a small radius.
Angle convention matches prc.degrade.motion_kernel: direction (cos a, sin a) in (x right, y down), a in [0, 180)."""
import numpy as np
import cv2
from .imaging import u8_to_lin
from .degrade import motion_kernel

R_MIN, R_MAX = 3, 80


def _grey_lin(img_u8):
    lin = u8_to_lin(img_u8)
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float64)


def cepstrum(img_u8):
    g = _grey_lin(img_u8)
    H, W = g.shape
    g = (g - g.mean()) * np.outer(np.hanning(H), np.hanning(W))
    P = np.abs(np.fft.fft2(g)) ** 2
    C = np.real(np.fft.ifft2(np.log(P + 1e-12 * P.mean() + 1e-20)))
    return np.fft.fftshift(C)


def estimate_psf(img_u8):
    """Returns dict(length, angle, strength): length in px at the image's own width (scaled to 640 px),
    angle in [0, 180) degrees, strength = depth of the cepstral minimum in robust-std units (large = blur present)."""
    C = cepstrum(img_u8)
    H, W = C.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.mgrid[-cy:H - cy, -cx:W - cx]
    r = np.hypot(xx, yy)
    ring = (r >= R_MIN) & (r <= R_MAX)
    vals = C[ring]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826 + 1e-12
    idx = np.argmin(np.where(ring, C, np.inf))
    py, px = np.unravel_index(idx, C.shape)
    dx, dy = px - cx, py - cy
    # sub-pixel refinement of the offset with a 3x3 parabola fit
    def sub(a, b, c):
        d = a - 2 * b + c
        return 0.0 if abs(d) < 1e-12 else 0.5 * (a - c) / d
    if 1 <= px < W - 1 and 1 <= py < H - 1:
        dx += sub(C[py, px - 1], C[py, px], C[py, px + 1])
        dy += sub(C[py - 1, px], C[py, px], C[py + 1, px])
    length = float(np.hypot(dx, dy)) * 640.0 / W
    angle = float(np.degrees(np.arctan2(dy, dx)) % 180.0)
    return dict(length=length, angle=angle, strength=float((med - C[py, px]) / mad))


def motion_kernel_from(length, angle):
    """Kernel for Wiener/RL deconvolution from an estimated (length, angle), same generator as the degradation."""
    return motion_kernel(max(1.0, float(length)), float(angle))


def angle_error(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)
