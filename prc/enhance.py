"""Classical enhancement matched to each degradation: CLAHE on luminance, non-local means, and dark-channel-prior
dehazing with guided-filter refinement (dark channel, airlight, transmission and guided filter written here)."""
import numpy as np
import cv2
from . import config as C
from .imaging import u8_to_lin, lin_to_u8


def clahe(img_u8):
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    cl = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP, tileGridSize=C.CLAHE_TILES)
    lab[..., 0] = cl.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def noise_sigma(img_u8):
    """Donoho's robust noise estimate: median absolute value of the finest diagonal Haar wavelet band / 0.6745,
    averaged over channels (8-bit units). The Haar band is computed directly on 2x2 blocks."""
    x = img_u8.astype(np.float64)
    H, W = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    x = x[:H, :W]
    hh = (x[0::2, 0::2] - x[0::2, 1::2] - x[1::2, 0::2] + x[1::2, 1::2]) / 2.0
    return float(np.mean([np.median(np.abs(hh[..., c])) / 0.6745 for c in range(x.shape[2])]))


def nlm(img_u8):
    """Non-local means with filter strength set from the robust noise estimate (8-bit units)."""
    sigma = noise_sigma(img_u8)
    h = max(1.0, C.NLM_H_PER_SIGMA * sigma)
    return cv2.fastNlMeansDenoisingColored(img_u8, None, h, h, C.NLM_TEMPLATE, C.NLM_SEARCH), sigma


def box(x, r):
    """Mean over a (2r+1)^2 window (normalised box filter, borders handled by OpenCV reflection)."""
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r, eps):
    """He, Sun & Tang guided filter with a grey guide I and input p (both float, HxW)."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def dark_channel(x, patch):
    return cv2.erode(x.min(axis=2), cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch)))


def dehaze_dcp(img_u8):
    """Dark channel prior dehazing (He et al. 2009) in linear intensity, transmission refined by the guided filter."""
    I = u8_to_lin(img_u8).astype(np.float32)
    dc = dark_channel(I, C.DCP_PATCH)
    n = max(1, int(round(C.DCP_TOP * dc.size)))
    top = np.argsort(dc.reshape(-1))[-n:]                       # brightest 0.1% of the dark channel
    cand = I.reshape(-1, 3)[top]
    A = cand[np.argmax(cand.sum(1))]                             # the brightest of those pixels
    A = np.maximum(A, 1e-3)
    t = 1 - C.DCP_OMEGA * dark_channel(I / A[None, None], C.DCP_PATCH)
    gray = cv2.cvtColor(np.clip(I, 0, 1), cv2.COLOR_RGB2GRAY)
    t = np.clip(guided_filter(gray, t.astype(np.float32), C.GUIDED_RADIUS, C.GUIDED_EPS), 0, 1)
    J = (I - A[None, None]) / np.maximum(t, C.DCP_T0)[..., None] + A[None, None]
    return lin_to_u8(J), dict(A=A.tolist(), t_median=float(np.median(t)))


def enhance(img_u8, kind):
    """Matched enhancement for a degradation kind. Returns (uint8 image, meta)."""
    method = C.ENHANCE_FOR[kind]
    if method == "clahe":
        return clahe(img_u8), {}
    if method == "nlm":
        out, s = nlm(img_u8)
        return out, dict(sigma_est=s)
    if method == "nlm+clahe":
        out, s = nlm(img_u8)
        return clahe(out), dict(sigma_est=s)
    if method == "dcp":
        return dehaze_dcp(img_u8)
    raise ValueError(method)
