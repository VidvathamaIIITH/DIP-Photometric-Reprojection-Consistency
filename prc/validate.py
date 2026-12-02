"""Harness validation (committed outcome 2): with ground-truth depth and pose the reprojection score P must be near its
minimum, and it must rise monotonically when the relative rotation is perturbed by 1, 2, 5 and 10 degrees.
Done at DUSt3R/MASt3R resolution (512x384) on all 100 manifest pairs, 5 random perturbation axes per angle.
Writes results/validation_harness.csv and results/validation_harness.json."""
import csv, json
import numpy as np
from . import config as C
from . import tum, manifest
from .imaging import model_image, model_depth, model_K
from .geometry import rel_pose_gt, perturb_rotation
from .consistency import reprojection_consistency

ANGLES = [0, 1, 2, 5, 10]
N_AXES = 5


def gt_geometry(seq, f1, f2, res_model="dust3r"):
    K, _ = tum.camera(seq)
    Km = model_K(res_model, K)
    _, d1 = tum.load_frame(seq, f1)
    _, d2 = tum.load_frame(seq, f2)
    d1m, d2m = model_depth(res_model, d1), model_depth(res_model, d2)
    X11 = tum.backproject(d1m, Km)
    T12 = np.linalg.inv(f1["c2w"]) @ f2["c2w"]                     # camera-2 -> camera-1
    X22 = tum.backproject(d2m, Km)
    X21 = X22 @ T12[:3, :3].T + T12[:3, 3]
    C1 = np.where(d1m > 0, 10.0, 0.0)
    C2 = np.where(d2m > 0, 10.0, 0.0)
    return X11, X21, C1, C2, Km


def main():
    rows = []
    for p in manifest.load():
        f1, f2 = manifest.frame_of(p, 1), manifest.frame_of(p, 2)
        X11, X21, C1, C2, Km = gt_geometry(p["seq"], f1, f2)
        im1, _ = tum.load_frame(p["seq"], f1)
        im2, _ = tum.load_frame(p["seq"], f2)
        A1, A2 = model_image("dust3r", im1), model_image("dust3r", im2)
        R, t = rel_pose_gt(f1["c2w"], f2["c2w"])
        rng = np.random.default_rng(0)
        for ang in ANGLES:
            for ax in range(1 if ang == 0 else N_AXES):
                Rp = R if ang == 0 else perturb_rotation(R, ang, rng)
                rc = reprojection_consistency(A1, A2, X11, X21, C1, C2, Rp, t, Km, C.CONF_THR_GT)
                rows.append(dict(pair_id=p["pair_id"], baseline=p["baseline"], angle=ang, axis=ax, P=rc["P"], cov=rc["cov"]))
    with open(f"{C.RESULTS}/validation_harness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # per pair: mean P over axes at each angle; monotonic if strictly increasing in angle
    pairs = sorted({r["pair_id"] for r in rows})
    per = {pid: [np.mean([r["P"] for r in rows if r["pair_id"] == pid and r["angle"] == a]) for a in ANGLES] for pid in pairs}
    mono = [all(np.diff(v) > 0) for v in per.values()]
    gt_min = [v[0] == min(v) for v in per.values()]
    summary = dict(angles=ANGLES, mean_P_by_angle=[float(np.mean([v[i] for v in per.values()])) for i in range(len(ANGLES))],
                   median_P_by_angle=[float(np.median([v[i] for v in per.values()])) for i in range(len(ANGLES))],
                   mean_cov_by_angle=[float(np.mean([r["cov"] for r in rows if r["angle"] == a])) for a in ANGLES],
                   frac_pairs_strictly_monotonic=float(np.mean(mono)), frac_pairs_gt_is_minimum=float(np.mean(gt_min)),
                   n_pairs=len(pairs), n_axes=N_AXES)
    summary["mean_P_monotonic"] = bool(all(np.diff(summary["mean_P_by_angle"]) > 0))
    json.dump(summary, open(f"{C.RESULTS}/validation_harness.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
