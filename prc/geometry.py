"""Pose recovery (PnP-RANSAC on predicted points), pose errors, pose AUC and depth metrics."""
import numpy as np
import cv2
from . import config as C


def pnp_pose(X21, C2, K, conf_thr, seed=0):
    """Camera-2 pose from view-2 pixels and their predicted points X21 (camera-1 frame), as in the proposal.
    Uses pixels with confidence >= conf_thr (falls back to the 10% most confident if fewer than PNP_MIN_POINTS).
    Returns dict(R, t, ok, n_points, n_inliers, fallback); R, t map camera-1 coordinates to camera-2 (x2 = R x1 + t)."""
    H, W = C2.shape
    v, u = np.mgrid[0:H, 0:W]
    finite = np.isfinite(X21).all(-1) & np.isfinite(C2)
    sel = finite & (C2 >= conf_thr)
    fallback = False
    if sel.sum() < C.PNP_MIN_POINTS:
        fallback = True
        thr = np.quantile(C2[finite], 0.9) if finite.any() else np.inf
        sel = finite & (C2 >= thr)
    idx = np.flatnonzero(sel)
    rng = np.random.default_rng(seed)
    if len(idx) > C.PNP_MAX_POINTS:
        idx = np.sort(rng.choice(idx, C.PNP_MAX_POINTS, replace=False))
    res = dict(R=None, t=None, ok=False, n_points=int(len(idx)), n_inliers=0, fallback=fallback)
    if len(idx) < 6:
        return res
    obj = X21.reshape(-1, 3)[idx].astype(np.float64)
    img = np.stack([u.reshape(-1)[idx], v.reshape(-1)[idx]], -1).astype(np.float64)
    cv2.setRNGSeed(int(seed))
    try:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, K.astype(np.float64), None, iterationsCount=C.PNP_ITERS,
                                                 reprojectionError=C.PNP_REPROJ_PX, confidence=C.PNP_CONF,
                                                 flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return res
    if not ok or inl is None or len(inl) < 6:
        return res
    inl = inl.reshape(-1)
    rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], K.astype(np.float64), None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    res.update(R=R, t=tvec.reshape(3), ok=True, n_inliers=int(len(inl)))
    return res


def fit_focal(X11, C1, K, conf_thr):
    """Intrinsics consistent with the predicted geometry: keep the known principal point, fit one focal length f to the
    view-1 point map in closed form, f = argmin sum (u - cx - f X/Z)^2 + (v - cy - f Y/Z)^2 over confident pixels.
    No ground truth is used. Returns (K_fit, f_fit / f_known)."""
    H, W = C1.shape
    v, u = np.mgrid[0:H, 0:W]
    m = np.isfinite(X11).all(-1) & (X11[..., 2] > 1e-6) & (C1 >= conf_thr)
    if m.sum() < C.PNP_MIN_POINTS:
        m = np.isfinite(X11).all(-1) & (X11[..., 2] > 1e-6)
    a = np.r_[X11[..., 0][m] / X11[..., 2][m], X11[..., 1][m] / X11[..., 2][m]]
    b = np.r_[u[m] - K[0, 2], v[m] - K[1, 2]]
    f = float(np.dot(a, b) / max(np.dot(a, a), 1e-12))
    if not np.isfinite(f) or f <= 0:
        return K.copy(), np.nan
    Kf = K.copy()
    Kf[0, 0] = Kf[1, 1] = f
    return Kf, f / K[0, 0]


def rel_pose_gt(c2w_1, c2w_2):
    """Ground-truth camera-1 -> camera-2 transform."""
    T = np.linalg.inv(c2w_2) @ c2w_1
    return T[:3, :3], T[:3, 3]


def rot_err_deg(R_pred, R_gt):
    c = (np.trace(R_pred.T @ R_gt) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def trans_err_deg(t_pred, t_gt):
    """Angle between translation directions (no sign folding: PnP fixes the sign)."""
    n = np.linalg.norm(t_pred) * np.linalg.norm(t_gt)
    if n < 1e-12:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(t_pred, t_gt) / n, -1, 1))))


def pose_errors(R, t, R_gt, t_gt):
    if R is None:
        return 180.0, 180.0
    return rot_err_deg(R, R_gt), trans_err_deg(t, t_gt)


def pose_auc(errors, thresholds=C.AUC_THRESHOLDS):
    """Area under the recall-vs-error curve up to each threshold, normalised (SuperGlue / LoFTR convention)."""
    errors = np.sort(np.asarray(errors, np.float64))
    recall = (np.arange(len(errors)) + 1) / len(errors)
    errors = np.r_[0.0, errors]
    recall = np.r_[0.0, recall]
    out = {}
    for th in thresholds:
        last = np.searchsorted(errors, th)
        r = np.r_[recall[:last], recall[last - 1]]
        e = np.r_[errors[:last], th]
        out[th] = float(np.trapz(r, x=e) / th)
    return out


def depth_metrics(pred, gt):
    """View-1 depth: per-frame median scaling on valid pixels, AbsRel and delta < 1.25."""
    valid = (gt > C.DEPTH_RANGE[0]) & (gt < C.DEPTH_RANGE[1]) & np.isfinite(pred) & (pred > 0)
    if valid.sum() < 100:
        return dict(absrel=np.nan, d125=np.nan, n_depth=int(valid.sum()))
    p, g = pred[valid].astype(np.float64), gt[valid].astype(np.float64)
    p = p * np.median(g) / np.median(p)
    return dict(absrel=float(np.mean(np.abs(p - g) / g)), d125=float(np.mean(np.maximum(p / g, g / p) < 1.25)),
                n_depth=int(valid.sum()))


def perturb_rotation(R, deg, rng):
    """Rotate R by `deg` degrees about a random axis (harness validation)."""
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    dR, _ = cv2.Rodrigues(ax * np.radians(deg))
    return dR @ R
