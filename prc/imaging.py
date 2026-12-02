"""Classical image operations used everywhere: colour transfer functions, model-specific resizing (with matching
intrinsics), SSIM (numpy reference + torch), and bilinear sampling. All implemented here; tests/test_harness.py checks
SSIM against scikit-image and bilinear sampling against cv2.remap."""
import numpy as np
import PIL.Image
import cv2
import torch
import torch.nn.functional as F
from scipy.ndimage import uniform_filter


# ---------------------------------------------------------------- sRGB <-> linear
def srgb_to_linear(x):
    """x in [0,1] (sRGB-encoded) -> approximately linear intensity (sRGB EOTF)."""
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def u8_to_lin(img_u8):
    return srgb_to_linear(img_u8.astype(np.float64) / 255.0)


def lin_to_u8(lin):
    return np.clip(np.round(linear_to_srgb(lin) * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- model preprocessing
def model_size(model, W=640, H=480):
    """Output (W', H', crop box) of each model's own preprocessing for a WxH input (same arithmetic as the repos)."""
    if model in ("dust3r", "mast3r"):                       # dust3r.utils.image.load_images(size=512)
        S = max(W, H)
        nw, nh = int(round(W * 512 / S)), int(round(H * 512 / S))
        cx, cy = nw // 2, nh // 2
        halfw, halfh = ((2 * cx) // 16) * 16 / 2, ((2 * cy) // 16) * 16 / 2
        box = (int(cx - halfw), int(cy - halfh), int(cx + halfw), int(cy + halfh))
        return nw, nh, box
    if model == "vggt":                                      # vggt.utils.load_fn.load_and_preprocess_images(mode="crop")
        nw = 518
        nh = round(H * (nw / W) / 14) * 14
        top = (nh - 518) // 2 if nh > 518 else 0
        return nw, nh, (0, top, nw, top + min(nh, 518))
    raise ValueError(model)


def model_image(model, img_u8):
    """RGB uint8 HxWx3 at native resolution -> the exact image the model sees, as float32 HxWx3 in [0,1]."""
    H, W = img_u8.shape[:2]
    nw, nh, box = model_size(model, W, H)
    pil = PIL.Image.fromarray(img_u8)
    if model in ("dust3r", "mast3r"):
        interp = PIL.Image.LANCZOS if max(W, H) > 512 else PIL.Image.BICUBIC
    else:
        interp = PIL.Image.BICUBIC
    pil = pil.resize((nw, nh), interp).crop(box)
    return np.asarray(pil).astype(np.float32) / 255.0       # what ToTensor gives for a uint8 PIL image


def model_K(model, K, W=640, H=480):
    """Intrinsics after the model's resize + crop (pixel-centre convention, x' = (x + .5) s - .5 - crop)."""
    nw, nh, box = model_size(model, W, H)
    sx, sy = nw / W, nh / H
    K2 = np.array(K, np.float64).copy()
    K2[0, 0] *= sx; K2[1, 1] *= sy
    K2[0, 2] = (K2[0, 2] + 0.5) * sx - 0.5 - box[0]
    K2[1, 2] = (K2[1, 2] + 0.5) * sy - 0.5 - box[1]
    return K2


def model_depth(model, depth, W=640, H=480):
    """GT depth (native) -> model resolution, nearest neighbour with centre-aligned sampling; 0 = invalid."""
    nw, nh, box = model_size(model, W, H)
    d = cv2.resize(depth.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST_EXACT)
    return d[box[1]:box[3], box[0]:box[2]]


# ---------------------------------------------------------------- SSIM
def ssim_map_np(a, b, win=3, data_range=1.0, K1=0.01, K2=0.03):
    """Per-pixel SSIM, numpy float64, identical definition to skimage.metrics.structural_similarity(full=True,
    gaussian_weights=False, use_sample_covariance=True): uniform window, reflect borders. a, b: HxW or HxWxC."""
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if a.ndim == 3:
        return np.stack([ssim_map_np(a[..., c], b[..., c], win, data_range, K1, K2) for c in range(a.shape[2])], -1)
    NP = win * win
    cov_norm = NP / (NP - 1)
    f = lambda x: uniform_filter(x, size=win, mode="reflect")
    ux, uy = f(a), f(b)
    vx = cov_norm * (f(a * a) - ux * ux)
    vy = cov_norm * (f(b * b) - uy * uy)
    vxy = cov_norm * (f(a * b) - ux * uy)
    C1, C2 = (K1 * data_range) ** 2, (K2 * data_range) ** 2
    return ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux ** 2 + uy ** 2 + C1) * (vx + vy + C2))


def _box_t(x, win):
    """Uniform (box) filter matching scipy.ndimage.uniform_filter(mode='reflect'). scipy's 'reflect' mirrors including
    the edge sample (c b a | a b c), unlike torch's 'reflect' padding, so the padding is built by hand."""
    p = win // 2
    x = torch.cat([x[..., :p, :].flip(-2), x, x[..., -p:, :].flip(-2)], -2) if p else x
    x = torch.cat([x[..., :, :p].flip(-1), x, x[..., :, -p:].flip(-1)], -1) if p else x
    return F.avg_pool2d(x, win, stride=1)


def ssim_map_t(a, b, win=3, data_range=1.0, K1=0.01, K2=0.03):
    """Torch version of ssim_map_np. a, b: (B, C, H, W) float. Returns (B, C, H, W)."""
    NP = win * win
    cov_norm = NP / (NP - 1)
    ux, uy = _box_t(a, win), _box_t(b, win)
    vx = cov_norm * (_box_t(a * a, win) - ux * ux)
    vy = cov_norm * (_box_t(b * b, win) - uy * uy)
    vxy = cov_norm * (_box_t(a * b, win) - ux * uy)
    C1, C2 = (K1 * data_range) ** 2, (K2 * data_range) ** 2
    return ((2 * ux * uy + C1) * (2 * vxy + C2)) / ((ux ** 2 + uy ** 2 + C1) * (vx + vy + C2))


# ---------------------------------------------------------------- bilinear sampling
def bilinear_np(img, x, y):
    """Sample img (HxW or HxWxC) at float pixel coords (x, y) (pixel centres at integers). Returns samples and a mask
    of points whose 4 neighbours are all inside the image."""
    H, W = img.shape[:2]
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    # valid if the point lies within the pixel-centre hull; at x == W-1 the +1 neighbour is clamped and has weight 0
    valid = (x >= 0) & (y >= 0) & (x <= W - 1) & (y <= H - 1)
    x0c, y0c = np.clip(x0, 0, W - 1), np.clip(y0, 0, H - 1)
    x1c, y1c = np.clip(x0 + 1, 0, W - 1), np.clip(y0 + 1, 0, H - 1)
    wx, wy = x - x0, y - y0
    if img.ndim == 3:
        wx, wy = wx[..., None], wy[..., None]
    out = (img[y0c, x0c] * (1 - wx) * (1 - wy) + img[y0c, x1c] * wx * (1 - wy)
           + img[y1c, x0c] * (1 - wx) * wy + img[y1c, x1c] * wx * wy)
    return out, valid


def bilinear_t(img, x, y):
    """Torch bilinear sampling. img (C, H, W); x, y (H', W') float pixel coords. Returns (C, H', W') and valid mask."""
    C, H, W = img.shape
    x0, y0 = torch.floor(x), torch.floor(y)
    valid = (x >= 0) & (y >= 0) & (x <= W - 1) & (y <= H - 1)
    wx, wy = (x - x0), (y - y0)
    x0i, y0i = x0.long().clamp(0, W - 1), y0.long().clamp(0, H - 1)
    x1i, y1i = (x0i + 1).clamp(0, W - 1), (y0i + 1).clamp(0, H - 1)
    flat = img.reshape(C, -1)
    g = lambda yy, xx: flat[:, (yy * W + xx).reshape(-1)].reshape(C, *x.shape)
    out = (g(y0i, x0i) * (1 - wx) * (1 - wy) + g(y0i, x1i) * wx * (1 - wy)
           + g(y1i, x0i) * (1 - wx) * wy + g(y1i, x1i) * wx * wy)
    return out, valid
