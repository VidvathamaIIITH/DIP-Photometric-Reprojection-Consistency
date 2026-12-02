"""Part II: the DIP perception front-end for navigation (Sense -> Assess -> Restore -> Reconstruct -> Verify -> Act).
Runs every restoration method of prc.restore (plus raw input and the Part-I matched enhancement) on the evaluation
subset: the 60 degradation pairs, both views degraded, severity 2 (moderate) and 4 (severe), seed 0, and the clean pair.
Besides pose and depth it records navigation metrics from a virtual laser scan of the view-1 depth map, and the
photometric score of every geometry on the raw degraded images (for P-guided selection among all candidates).
Output: results/raw_frontend/frontend__<models>.csv (resumable).
Usage: python -m prc.frontend --models mast3r,dust3r"""
import argparse, csv, json, os, time, traceback
import numpy as np
import torch
from . import config as C
from . import manifest
from .runner import PairData
from .degrade import degrade, rng_for, exposure_direction
from .enhance import enhance
from .restore import BANK, restore
from .imaging import model_image, model_depth
from .geometry import pnp_pose, pose_errors, depth_metrics, fit_focal
from .consistency import reprojection_consistency
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

LEVELS = [2, 4]
SEED = 0
SCAN_BAND = (0.40, 0.60)       # image rows (fraction of height) that form the virtual laser scan
SCAN_PCT = 10                  # per column, the 10th percentile of depth = nearest obstacle, robust to outliers
SCAN_TOL = 1.10                # a column is "unsafe" if the predicted range exceeds the true range by more than 10 %
OUT = f"{C.RESULTS}/raw_frontend"
FIELDS = ["stage", "model", "pair_id", "seq", "category", "baseline", "deg", "level", "method", "exp_dir",
          "rot_err", "trans_err", "max_err", "head_rot_err", "head_trans_err", "absrel", "d125",
          "scan_absrel", "scan_unsafe", "scan_phantom", "scan_cols",
          "P_oracle", "cov_oracle", "P_deploy", "cov_deploy", "P_rawimg", "cov_rawimg", "conf_mean",
          "psnr", "ssim", "meta", "t_restore", "t_infer"]


def methods_for(kind):
    if kind == "clean":
        return ["none"]
    return ["none"] + (["matched"] if kind in C.ENHANCE_FOR else []) + BANK[kind]


def conditions(extra=()):
    pairs = [p for p in manifest.load() if p["degrade_set"]]
    out = [(p, "clean", 0, "none") for p in pairs]
    for p in pairs:
        for k in C.DEGRADATIONS:
            for lv in LEVELS:
                out += [(p, k, lv, m) for m in methods_for(k) + [e for (kk, e) in extra if kk == k]]
    return out


def degraded_pair(p, kind, level):
    """Both views degraded exactly as in Part I (same per-view seeds); returns images and per-view meta."""
    D = PairData.get(p)
    if kind == "clean":
        return D["im"], [{}, {}], "-"
    exp_dir = exposure_direction(p["pair_id"], SEED) if kind == "exposure" else "-"
    raw, meta = [], []
    for v in (0, 1):
        im, m = degrade(D["im"][v], kind, level, rng_for(p["pair_id"], kind, level, v, SEED),
                        depth_filled=D["filled"][v], exp_dir=exp_dir)
        raw.append(im); meta.append(m)
    return tuple(raw), meta, exp_dir


def apply_method(raw, kind, method, meta, psf_est=None):
    if method == "none":
        return raw, []
    out, mm = [], []
    for v in (0, 1):
        if method == "matched":
            im, m = enhance(raw[v], kind)
        elif method == "wiener_known":
            im, m = restore(raw[v], method, psf=(meta[v]["length"], meta[v]["angle"]))
        elif method == "wiener_est":
            im, m = restore(raw[v], method, psf=psf_est[v])
        else:
            im, m = restore(raw[v], method)
        out.append(im); mm.append(m)
    return tuple(out), mm


def virtual_scan(pred_z, gt):
    """Depth image -> laser scan: per column of a horizontal band, the 10th-percentile depth over pixels with GT.
    The prediction is median-scaled to GT first (monocular scale), as for AbsRel."""
    H = gt.shape[0]
    r0, r1 = int(SCAN_BAND[0] * H), int(SCAN_BAND[1] * H)
    valid = (gt > C.DEPTH_RANGE[0]) & (gt < C.DEPTH_RANGE[1]) & np.isfinite(pred_z) & (pred_z > 0)
    if valid.sum() < 100:
        return dict(scan_absrel=np.nan, scan_unsafe=np.nan, scan_phantom=np.nan, scan_cols=0)
    s = np.median(gt[valid]) / np.median(pred_z[valid])
    P, G, V = pred_z[r0:r1] * s, gt[r0:r1], valid[r0:r1]
    rp, rg = [], []
    for c in range(gt.shape[1]):
        m = V[:, c]
        if m.sum() >= 5:
            rp.append(np.percentile(P[m, c], SCAN_PCT)); rg.append(np.percentile(G[m, c], SCAN_PCT))
    if len(rg) < 20:
        return dict(scan_absrel=np.nan, scan_unsafe=np.nan, scan_phantom=np.nan, scan_cols=len(rg))
    rp, rg = np.asarray(rp), np.asarray(rg)
    return dict(scan_absrel=float(np.mean(np.abs(rp - rg) / rg)), scan_unsafe=float(np.mean(rp > SCAN_TOL * rg)),
                scan_phantom=float(np.mean(rp < rg / SCAN_TOL)), scan_cols=len(rg))


def run_one(model, p, raw, inputs, thr):
    D = PairData.get(p)
    o = model(inputs[0], inputs[1], D["K"])
    Kf, _ = fit_focal(o["X11"], o["C1"], o["K"], thr)
    pp = pnp_pose(o["X21"], o["C2"], Kf, thr, seed=SEED)
    rot, tr = pose_errors(pp["R"], pp["t"], D["R"], D["t"])
    gt = model_depth(model.name, D["depth"][0])
    dm = depth_metrics(o["X11"][..., 2], gt)
    sc = virtual_scan(o["X11"][..., 2], gt)
    args = (o["X11"], o["X21"], o["C1"], o["C2"], pp["R"], pp["t"], Kf, thr)
    rc_o = reprojection_consistency(model_image(model.name, D["im"][0]), model_image(model.name, D["im"][1]), *args)
    rc_d = reprojection_consistency(o["A1"], o["A2"], *args)
    same_raw = all(np.array_equal(raw[v], inputs[v]) for v in (0, 1))
    rc_r = rc_d if same_raw else reprojection_consistency(model_image(model.name, raw[0]), model_image(model.name, raw[1]), *args)
    row = dict(rot_err=rot, trans_err=tr, max_err=max(rot, tr), absrel=dm["absrel"], d125=dm["d125"], **sc,
               P_oracle=rc_o["P"], cov_oracle=rc_o["cov"], P_deploy=rc_d["P"], cov_deploy=rc_d["cov"],
               P_rawimg=rc_r["P"], cov_rawimg=rc_r["cov"],
               conf_mean=float(np.mean([o["C1"].mean(), o["C2"].mean()])), head_rot_err=np.nan, head_trans_err=np.nan,
               t_infer=o["t_infer"])
    if "head_R" in o:
        row["head_rot_err"], row["head_trans_err"] = pose_errors(o["head_R"], o["head_t"], D["R"], D["t"])
    return row


def load_psf_estimates():
    """Blind PSF estimates (prc.psf_estimate, out-of-fold) for the blur rows of the subset, if available."""
    f = f"{C.RESULTS}/nriqa/predictions_subset.csv"
    if not os.path.exists(f):
        return {}
    import pandas as pd
    d = pd.read_csv(f)
    d = d[d.deg == "motion_blur"]
    est = {}
    for (pid, lv), g in d.groupby(["pair_id", "level"]):
        g = g.set_index("view")
        est[(pid, int(lv))] = [(float(g.loc[v, "psf_len"]), float(g.loc[v, "psf_angle"])) for v in (1, 2)]
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(C.MODELS))
    ap.add_argument("--extra", default="", help="e.g. motion_blur:wiener_est")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    names = a.models.split(",")
    extra = [tuple(e.split(":")) for e in a.extra.split(",") if e]
    psf_est = load_psf_estimates() if extra else {}
    os.makedirs(OUT, exist_ok=True)
    out = f"{OUT}/frontend__{'-'.join(names)}.csv"
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {(r["model"], r["pair_id"], r["deg"], r["level"], r["method"]) for r in csv.DictReader(f)}
    conds = conditions(extra)
    if a.limit:
        conds = conds[:a.limit]
    from .models import load_model
    from .calibrate import load_thresholds
    thr = load_thresholds()
    models = {n: load_model(n) for n in names}
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader()
    cache_key, cache = None, None
    t_start, n_done = time.time(), 0
    for ci, (p, kind, level, method) in enumerate(conds):
        todo = [n for n in names if (n, p["pair_id"], kind, str(level), method) not in done]
        if not todo:
            continue
        try:
            if cache_key != (p["pair_id"], kind, level):
                cache_key, cache = (p["pair_id"], kind, level), degraded_pair(p, kind, level)
            raw, meta, exp_dir = cache
            t0 = time.perf_counter()
            inputs, mm = apply_method(raw, kind, method, meta, psf_est.get((p["pair_id"], level)))
            t_restore = (time.perf_counter() - t0) / 2
            D = PairData.get(p)
            q = [(peak_signal_noise_ratio(D["im"][v], inputs[v], data_range=255) if not np.array_equal(D["im"][v], inputs[v]) else 99.0,
                  structural_similarity(D["im"][v], inputs[v], channel_axis=2, data_range=255)) for v in (0, 1)]
            for n in todo:
                r = run_one(models[n], p, raw, inputs, thr[n])
                r.update(stage="frontend", model=n, pair_id=p["pair_id"], seq=p["short"], category=p["category"],
                         baseline=p["baseline"], deg=kind, level=level, method=method, exp_dir=exp_dir,
                         psnr=float(np.mean([x[0] for x in q])), ssim=float(np.mean([x[1] for x in q])),
                         meta=json.dumps(mm, default=float) if mm else "", t_restore=t_restore)
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
            f.flush()
        except Exception:
            traceback.print_exc()
            with open(f"{C.LOGS}/failures_frontend.txt", "a") as ff:
                ff.write(f"{p['pair_id']} {kind} {level} {method}\n{traceback.format_exc()}\n")
            continue
        n_done += 1
        if n_done % 25 == 0:
            el = time.time() - t_start
            print(f"[frontend {'-'.join(names)}] {ci + 1}/{len(conds)} conditions, {el / n_done:.2f} s/cond", flush=True)
    f.close()
    print("finished frontend", names, flush=True)


if __name__ == "__main__":
    main()
