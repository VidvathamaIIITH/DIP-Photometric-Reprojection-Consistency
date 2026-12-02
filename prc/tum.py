"""TUM RGB-D access: extraction, timestamp association, ground-truth pose interpolation, fr1 undistortion.
Poses are camera-to-world 4x4 matrices of the RGB optical frame (x right, y down, z forward), in metres."""
import os, tarfile, functools
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from . import config as C


def extract(seq):
    """Extract rgb/, depth/ and the txt files of one sequence from its archive into SEQ_DIR (idempotent)."""
    out = f"{C.SEQ_DIR}/{seq}"
    if os.path.exists(f"{out}/.complete"):
        return out
    os.makedirs(C.SEQ_DIR, exist_ok=True)
    with tarfile.open(f"{C.TGZ}/{seq}.tgz") as tf:
        members = [m for m in tf.getmembers() if m.isfile() and (
            m.name.endswith(".txt") or "/rgb/" in m.name or "/depth/" in m.name)]
        for m in members:                              # archives contain a top-level folder named like the sequence
            if not m.name.startswith(seq + "/") or ".." in m.name:
                raise RuntimeError(f"unexpected member {m.name}")
        tf.extractall(C.SEQ_DIR, members=members)
    open(f"{out}/.complete", "w").close()
    return out


def _read_list(path):
    rows = []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        rows.append(line.split())
    return rows


def _quat_to_R(q):                                     # q = (qx, qy, qz, qw)
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _slerp(q0, q1, s):
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


@functools.lru_cache(maxsize=None)
def frames(seq):
    """List of dicts (rgb, depth, t, c2w) for every RGB frame that has a depth frame within MAX_ASSOC_DT and
    ground-truth samples on both sides within MAX_GT_GAP. Ordered by time; 'idx' is the position in rgb.txt."""
    root = extract(seq)
    rgb = [(float(a[0]), a[1]) for a in _read_list(f"{root}/rgb.txt")]
    dep = [(float(a[0]), a[1]) for a in _read_list(f"{root}/depth.txt")]
    gt = np.array([[float(v) for v in a] for a in _read_list(f"{root}/groundtruth.txt")])
    dts = np.array([d[0] for d in dep])
    gts = gt[:, 0]
    out = []
    for idx, (t, f) in enumerate(rgb):
        j = int(np.argmin(np.abs(dts - t)))
        if abs(dts[j] - t) > C.MAX_ASSOC_DT:
            continue
        k = int(np.searchsorted(gts, t))
        if k == 0 or k >= len(gts) or (t - gts[k - 1]) > C.MAX_GT_GAP or (gts[k] - t) > C.MAX_GT_GAP:
            continue
        s = (t - gts[k - 1]) / (gts[k] - gts[k - 1])
        p = (1 - s) * gt[k - 1, 1:4] + s * gt[k, 1:4]
        q = _slerp(gt[k - 1, 4:8], gt[k, 4:8], s)
        T = np.eye(4); T[:3, :3] = _quat_to_R(q); T[:3, 3] = p
        out.append(dict(idx=idx, t=t, rgb=f"{root}/{f}", depth=f"{root}/{dep[j][1]}", c2w=T))
    return out


def camera(seq):
    cam = C.CAMERAS[C.SEQUENCES[seq][0]]
    K = np.array([[cam["fx"], 0, cam["cx"]], [0, cam["fy"], cam["cy"]], [0, 0, 1.0]])
    return K, np.array(cam["dist"], np.float64)


@functools.lru_cache(maxsize=None)
def _undistort_maps(seq):
    K, dist = camera(seq)
    if not np.any(dist):
        return None
    m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, K, (640, 480), cv2.CV_32FC1)
    return m1, m2


def load_frame(seq, fr):
    """Returns RGB uint8 (480x640x3), GT depth in metres (0 = missing), both undistorted to the pinhole K."""
    rgb = cv2.cvtColor(cv2.imread(fr["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    d = cv2.imread(fr["depth"], cv2.IMREAD_UNCHANGED).astype(np.float32) / C.DEPTH_FACTOR
    maps = _undistort_maps(seq)
    if maps is not None:
        rgb = cv2.remap(rgb, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        d = cv2.remap(d, maps[0], maps[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    d[(d < C.DEPTH_RANGE[0]) | (d > C.DEPTH_RANGE[1])] = 0
    return rgb, d


def fill_depth(d):
    """Nearest-valid hole filling (used only to synthesise haze, never for evaluation)."""
    holes = d <= 0
    if not holes.any():
        return d.copy()
    idx = distance_transform_edt(holes, return_distances=False, return_indices=True)
    return d[idx[0], idx[1]]


def backproject(depth, K):
    """Depth (HxW) -> points in that camera's frame (HxWx3); NaN where depth is 0."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    z = depth.astype(np.float64)
    X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], -1)
    X[z <= 0] = np.nan
    return X
