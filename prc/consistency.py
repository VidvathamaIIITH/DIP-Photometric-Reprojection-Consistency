"""Symmetric photometric reprojection consistency P (proposal Eqs. 1-2).

Direction 1->2: a view-1 pixel p with predicted point X(p) (camera-1 frame) goes to p' = pi(K (R X(p) + t)) in view 2,
and I_hat1(p) = I2(p') by bilinear interpolation. Per-pixel error e = alpha/2 (1 - SSIM) + (1 - alpha) |I1 - I_hat1|.
Valid set Omega: positive depth, inside view 2, source confidence >= the model's threshold, and depth consistent with view 2's own
prediction at p' within OCC_TOL (occlusion test). SSIM uses a win x win window, so Omega is eroded by that window: a
pixel counts only if its whole window is valid. Direction 2->1 uses view 2's points X21 (already in camera-1 frame),
projected with K into view 1. P is the mean of the two directional scores; coverage |Omega| / HW likewise."""
import numpy as np
import torch
import torch.nn.functional as F
from . import config as C
from .imaging import ssim_map_t, bilinear_t


def _t(x, dev):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=dev)


def _direction(I_ref, I_other, X, conf, depth_other, K, conf_thr, keep_maps=False):
    """I_ref, I_other: (3,H,W). X: (H,W,3) points of reference pixels expressed in the OTHER camera's frame.
    conf: (H,W) confidence of reference pixels. depth_other: (H,W) other view's own predicted depth (its frame)."""
    H, W = conf.shape
    z = X[..., 2]
    finite = torch.isfinite(X).all(-1) & torch.isfinite(conf)
    zs = torch.where(finite & (z > 1e-6), z, torch.ones_like(z))
    u = K[0, 0] * X[..., 0] / zs + K[0, 2]
    v = K[1, 1] * X[..., 1] / zs + K[1, 2]
    u = torch.where(finite, u, torch.full_like(u, -1e6))
    v = torch.where(finite, v, torch.full_like(v, -1e6))
    warped, inside = bilinear_t(I_other, u, v)
    valid = finite & (z > 1e-6) & inside & (conf >= conf_thr)
    # occlusion / consistency test against the other view's own depth (nearest pixel)
    ui = torch.round(u).long().clamp(0, W - 1)
    vi = torch.round(v).long().clamp(0, H - 1)
    d_o = depth_other[vi, ui]
    valid &= torch.isfinite(d_o) & (d_o > 1e-6) & ((z - d_o).abs() <= C.OCC_TOL * d_o.abs())
    # erode by the SSIM window so every counted SSIM value comes from fully valid windows
    r = C.SSIM_WIN // 2
    om = (-F.max_pool2d(-valid.float()[None, None], C.SSIM_WIN, stride=1, padding=r))[0, 0] > 0.5
    warped = torch.where(valid[None], warped, I_ref)              # filler only; never inside an eroded window
    ssim = ssim_map_t(I_ref[None], warped[None], win=C.SSIM_WIN)[0].mean(0)
    l1 = (I_ref - warped).abs().mean(0)
    err = C.ALPHA / 2 * (1 - ssim) + (1 - C.ALPHA) * l1
    n = int(om.sum())
    cov = n / (H * W)
    P = float(err[om].mean()) if cov >= C.MIN_COVERAGE else 1.0
    out = dict(P=P, cov=cov, n=n)
    if keep_maps:
        out.update(err=err.cpu().numpy(), mask=om.cpu().numpy(), warped=warped.permute(1, 2, 0).cpu().numpy())
    return out


def reprojection_consistency(A1, A2, X11, X21, C1, C2, R, t, K, conf_thr, device="cuda", keep_maps=False):
    """A1, A2: HxWx3 float images in [0,1] that are warped (clean for oracle P, model inputs for deployable P).
    X11, X21: HxWx3 predicted points of view-1 / view-2 pixels in camera-1 frame. C1, C2: confidences.
    R, t: camera-1 -> camera-2 transform (x2 = R x1 + t). K: intrinsics at this resolution.
    Returns P (mean of both directions), coverage, and per-direction values."""
    if R is None:
        return dict(P=1.0, cov=0.0, P12=1.0, P21=1.0, cov12=0.0, cov21=0.0)
    with torch.no_grad():
        A1t, A2t = _t(A1, device).permute(2, 0, 1), _t(A2, device).permute(2, 0, 1)
        X11t, X21t = _t(X11, device), _t(X21, device)
        C1t, C2t = _t(C1, device), _t(C2, device)
        Rt, tt, Kt = _t(R, device), _t(np.asarray(t).reshape(3), device), _t(K, device)
        X11_c2 = X11t @ Rt.T + tt                 # view-1 points in camera-2 frame
        X21_c2 = X21t @ Rt.T + tt                 # view-2 points in camera-2 frame -> view 2's own depth
        d12 = _direction(A1t, A2t, X11_c2, C1t, X21_c2[..., 2], Kt, conf_thr, keep_maps)
        d21 = _direction(A2t, A1t, X21t, C2t, X11t[..., 2], Kt, conf_thr, keep_maps)
    out = dict(P=(d12["P"] + d21["P"]) / 2, cov=(d12["cov"] + d21["cov"]) / 2,
               P12=d12["P"], P21=d21["P"], cov12=d12["cov"], cov21=d21["cov"])
    if keep_maps:
        out["maps12"], out["maps21"] = d12, d21
    return out
