"""Restoration bank of the navigation front-end: classical image processing from the course, one family per
degradation. Every method maps an RGB uint8 image to an RGB uint8 image and returns (image, meta).

  motion blur : Wiener deconvolution with the known motion PSF (on a robot the PSF follows from IMU/odometry and the
                exposure time), Wiener with a blindly estimated PSF, and unsharp masking (blind sharpening)
  noise       : Gaussian low-pass in the frequency domain, adaptive median, bilateral; (non-local means: enhance stage)
  low light   : automatic gamma (power law), bilateral + gamma, homomorphic filtering; (NLM+CLAHE: enhance stage)
  exposure    : automatic gamma, global histogram equalisation; (CLAHE: enhance stage)
  haze        : percentile contrast stretch, histogram equalisation; (dark-channel prior: enhance stage)
Deconvolution and the frequency-domain filters run on the FFT of a reflect-padded image; deconvolution works in linear
intensity, where the blur was formed."""
import numpy as np
import cv2
from .imaging import u8_to_lin, lin_to_u8
from .degrade import motion_kernel
from .enhance import noise_sigma

WIENER_K = 1e-2          # noise-to-signal power ratio of the Wiener filter (chosen on one pair: 1e-4..3e-2 swept)
UNSHARP_SIGMA, UNSHARP_AMOUNT = 2.0, 1.5
GAUSS_LP_D0 = 0.15       # cycles/pixel, cutoff of the Gaussian low-pass H = exp(-D^2 / 2 D0^2)
HOMO_GL, HOMO_GH, HOMO_D0 = 0.5, 1.5, 0.02   # homomorphic high-emphasis filter: gamma_L, gamma_H, cutoff (cycles/px)
GAMMA_TARGET = 0.45      # target median luminance after automatic gamma


# ----------------------------------------------------------------------------- frequency-domain helpers
def _pad(x, p):
    return np.pad(x, ((p, p), (p, p)) + ((0, 0),) * (x.ndim - 2), mode="reflect")


def _freq_grid(H, W):
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    return np.sqrt(fx ** 2 + fy ** 2)


def psf2otf(k, shape):
    """Optical transfer function of a centred kernel k for an image of the given shape (circularly shifted)."""
    big = np.zeros(shape, np.float64)
    kh, kw = k.shape
    big[:kh, :kw] = k
    big = np.roll(big, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(big)


def wiener_deconv_lin(lin, k, K=WIENER_K):
    """Wiener deconvolution F = H* G / (|H|^2 + K) per channel, on a reflect-padded linear image."""
    p = max(k.shape) * 2
    out = np.empty_like(lin)
    for c in range(lin.shape[2]):
        g = _pad(lin[..., c], p)
        Hk = psf2otf(k, g.shape)
        F = np.conj(Hk) * np.fft.fft2(g) / (np.abs(Hk) ** 2 + K)
        out[..., c] = np.real(np.fft.ifft2(F))[p:-p, p:-p]
    return out


def fd_filter(x, Hfun):
    """Apply a real, radially defined transfer function H(D) to a 2-D float array (reflect padded)."""
    p = 32
    g = _pad(x, p)
    D = _freq_grid(*g.shape)
    return np.real(np.fft.ifft2(np.fft.fft2(g) * Hfun(D)))[p:-p, p:-p]


def _luma(img_u8):
    return cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0


def _apply_luma_gain(img_u8, y_old, y_new):
    """Change luminance while keeping chromaticity: scale RGB by y_new / y_old."""
    g = (y_new + 1e-3) / (y_old + 1e-3)
    return np.clip(img_u8.astype(np.float64) * g[..., None], 0, 255).round().astype(np.uint8)


# ----------------------------------------------------------------------------- methods
def wiener_known(img_u8, length, angle):
    k = motion_kernel(length, angle).astype(np.float64)
    return lin_to_u8(wiener_deconv_lin(u8_to_lin(img_u8), k)), dict(length=length, angle=angle)


def unsharp(img_u8):
    x = img_u8.astype(np.float64)
    b = cv2.GaussianBlur(x, (0, 0), UNSHARP_SIGMA, borderType=cv2.BORDER_REFLECT)
    return np.clip(x + UNSHARP_AMOUNT * (x - b), 0, 255).round().astype(np.uint8), {}


def gauss_lowpass(img_u8):
    x = img_u8.astype(np.float64)
    H = lambda D: np.exp(-D ** 2 / (2 * GAUSS_LP_D0 ** 2))
    out = np.stack([fd_filter(x[..., c], H) for c in range(3)], -1)
    return np.clip(out, 0, 255).round().astype(np.uint8), {}


def median_adaptive(img_u8):
    s = noise_sigma(img_u8)
    k = 3 if s < 10 else 5
    return cv2.medianBlur(img_u8, k), dict(sigma_est=s, ksize=k)


def bilateral(img_u8):
    s = noise_sigma(img_u8)
    return cv2.bilateralFilter(img_u8, 9, max(10.0, 2.5 * s), 5), dict(sigma_est=s)


def auto_gamma(img_u8):
    y = _luma(img_u8)
    m = float(np.clip(np.median(y), 1e-3, 0.999))
    g = float(np.clip(np.log(GAMMA_TARGET) / np.log(m), 0.2, 5.0))
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).round().astype(np.uint8)
    return cv2.LUT(img_u8, lut), dict(gamma=g, median_in=m)


def bilateral_gamma(img_u8):
    a, m1 = bilateral(img_u8)
    b, m2 = auto_gamma(a)
    return b, {**m1, **m2}


def hist_eq(img_u8):
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.equalizeHist(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), {}


def homomorphic(img_u8):
    """Illumination-reflectance separation: log(1+Y), high-emphasis filter H = (gH-gL)(1-exp(-D^2/2D0^2)) + gL, exp,
    then a 1-99 percentile stretch of the result; chromaticity is kept."""
    y = _luma(img_u8)
    z = np.log1p(y * 255.0)
    H = lambda D: (HOMO_GH - HOMO_GL) * (1 - np.exp(-D ** 2 / (2 * HOMO_D0 ** 2))) + HOMO_GL
    yn = np.expm1(fd_filter(z, H))
    lo, hi = np.percentile(yn, [1, 99])
    yn = np.clip((yn - lo) / max(hi - lo, 1e-6), 0, 1)
    return _apply_luma_gain(img_u8, y, yn), {}


def contrast_stretch(img_u8):
    x = img_u8.astype(np.float64)
    out = np.empty_like(x)
    for c in range(3):
        lo, hi = np.percentile(x[..., c], [1, 99])
        out[..., c] = (x[..., c] - lo) / max(hi - lo, 1e-6) * 255.0
    return np.clip(out, 0, 255).round().astype(np.uint8), {}


BANK = {   # degradation -> new methods evaluated in the front-end study (existing matched method: enhance stage)
    "motion_blur": ["wiener_known", "unsharp"],
    "noise": ["gauss_lp", "median", "bilateral"],
    "low_light": ["gamma", "bilateral_gamma", "homomorphic"],
    "exposure": ["gamma", "hist_eq"],
    "haze": ["stretch", "hist_eq"],
}
FUN = {"unsharp": unsharp, "gauss_lp": gauss_lowpass, "median": median_adaptive, "bilateral": bilateral,
       "gamma": auto_gamma, "bilateral_gamma": bilateral_gamma, "homomorphic": homomorphic, "hist_eq": hist_eq,
       "stretch": contrast_stretch}
LABEL = {"none": "raw", "matched": "Part-I matched", "wiener_known": "Wiener, known PSF", "wiener_est": "Wiener, estimated PSF",
         "unsharp": "unsharp mask", "gauss_lp": "Gaussian LPF", "median": "median", "bilateral": "bilateral",
         "gamma": "auto gamma", "bilateral_gamma": "bilateral+gamma", "homomorphic": "homomorphic", "hist_eq": "hist. equal.",
         "stretch": "contrast stretch"}


def restore(img_u8, method, psf=None):
    if method in ("wiener_known", "wiener_est"):
        return wiener_known(img_u8, *psf)
    return FUN[method](img_u8)
