"""Frequency-domain and intensity statistics of a degraded image relative to its clean version (proposal Sec. 3.4)."""
import numpy as np
import cv2

R0 = 0.25            # cycles/pixel (half of Nyquist): "high frequency" means radius > R0
N_BINS = 64


def gray(img_u8):
    return cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0


def radial_spectrum(img_u8):
    """Radially averaged power spectrum S(r) of the mean-removed, Hann-windowed grey image.
    Returns bin centres (cycles/pixel, 0..0.5*sqrt2 clipped to 0.5) and S."""
    g = gray(img_u8)
    H, W = g.shape
    win = np.outer(np.hanning(H), np.hanning(W))
    F = np.fft.fft2((g - g.mean()) * win)
    Pw = np.abs(F) ** 2 / (H * W)
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    edges = np.linspace(0, 0.5, N_BINS + 1)
    idx = np.digitize(r.reshape(-1), edges) - 1
    ok = (idx >= 0) & (idx < N_BINS)
    S = np.bincount(idx[ok], Pw.reshape(-1)[ok], N_BINS) / np.maximum(np.bincount(idx[ok], None, N_BINS), 1)
    return (edges[:-1] + edges[1:]) / 2, S


def hf_ratio(deg_u8, clean_u8):
    """rho = sum_{r > R0} S_deg(r) / sum_{r > R0} S_clean(r)."""
    r, Sd = radial_spectrum(deg_u8)
    _, Sc = radial_spectrum(clean_u8)
    m = r > R0
    return float(Sd[m].sum() / max(Sc[m].sum(), 1e-20))


def local_contrast(img_u8, win=7):
    g = gray(img_u8)
    mu = cv2.boxFilter(g, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    var = cv2.boxFilter(g * g, -1, (win, win), borderType=cv2.BORDER_REFLECT) - mu * mu
    return float(np.sqrt(np.clip(var, 0, None)).mean())


def contrast_ratio(deg_u8, clean_u8):
    """Retained local contrast: mean 7x7 local standard deviation, degraded / clean."""
    return local_contrast(deg_u8) / max(local_contrast(clean_u8), 1e-12)


def clipped_fraction(img_u8):
    """Fraction of pixels with any channel at 0 or 255."""
    return float(((img_u8 == 0) | (img_u8 == 255)).any(-1).mean())


def image_stats(deg_u8, clean_u8):
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    return dict(rho=hf_ratio(deg_u8, clean_u8), contrast=contrast_ratio(deg_u8, clean_u8),
                clip=clipped_fraction(deg_u8), clip_clean=clipped_fraction(clean_u8),
                psnr=float(peak_signal_noise_ratio(clean_u8, deg_u8, data_range=255)) if not np.array_equal(clean_u8, deg_u8) else float("inf"),
                ssim=float(structural_similarity(clean_u8, deg_u8, channel_axis=2, data_range=255)))
