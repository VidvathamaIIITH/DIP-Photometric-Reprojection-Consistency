"""Experiment engine. Stages:
  clean    100 pairs, clean inputs                                         (committed outcome 3)
  degrade  60 pairs x 5 degradations x 4 levels x 2 symmetries x 3 seeds   (outcome 4)
  enhance  60 pairs x {exposure, low light, noise, haze} x 4 x 2 x 3, matched enhancement applied to both inputs (outcome 6)
Each (condition, model) writes one row to results/raw/<stage>__<models>.csv; reruns skip rows already present.
Usage: python -m prc.runner --stage degrade --models vggt [--limit N]"""
import argparse, csv, os, time, json, traceback
import numpy as np
import torch
from . import config as C
from . import tum, manifest
from .degrade import degrade, rng_for, exposure_direction
from .enhance import enhance
from .imaging import model_image, model_depth
from .geometry import pnp_pose, rel_pose_gt, pose_errors, depth_metrics, fit_focal
from .consistency import reprojection_consistency
from .spectral import image_stats

FIELDS = ["stage", "model", "pair_id", "seq", "category", "baseline", "deg", "level", "sym", "seed", "enh", "exp_dir",
          "rot_err", "trans_err", "max_err", "focal_ratio", "rot_err_knownK", "trans_err_knownK", "max_err_knownK", "pnp_ok", "pnp_points", "pnp_inliers", "pnp_fallback",
          "absrel", "d125", "n_depth",
          "P_oracle", "P12_oracle", "P21_oracle", "cov_oracle", "P_deploy", "P12_deploy", "P21_deploy", "cov_deploy",
          "P_select", "cov_select", "conf_mean", "conf_median",
          "head_rot_err", "head_trans_err",
          "rho", "contrast", "clip", "psnr", "ssim", "enh_meta",
          "t_infer", "t_pnp", "t_P", "t_prep"]


def conditions(stage, pairs):
    if stage == "clean":
        return [(p, "clean", 0, "-", 0, "none") for p in pairs]
    sub = [p for p in pairs if p["degrade_set"]]
    kinds = C.DEGRADATIONS if stage == "degrade" else list(C.ENHANCE_FOR)
    enh = "none" if stage == "degrade" else "matched"
    return [(p, k, l, s, sd, enh) for p in sub for k in kinds for l in C.LEVELS for s in C.SYMMETRY for sd in C.SEEDS]


class PairData:
    """Clean frames, GT depth/poses and intrinsics of one manifest pair (cached)."""
    _cache = {}

    @classmethod
    def get(cls, p):
        if p["pair_id"] not in cls._cache:
            cls._cache.clear()
            f1, f2 = manifest.frame_of(p, 1), manifest.frame_of(p, 2)
            im1, d1 = tum.load_frame(p["seq"], f1)
            im2, d2 = tum.load_frame(p["seq"], f2)
            K, _ = tum.camera(p["seq"])
            R, t = rel_pose_gt(f1["c2w"], f2["c2w"])
            cls._cache[p["pair_id"]] = dict(im=(im1, im2), depth=(d1, d2), K=K, R=R, t=t,
                                            filled=(tum.fill_depth(d1), tum.fill_depth(d2)))
        return cls._cache[p["pair_id"]]


def make_inputs(p, kind, level, sym, seed, enh):
    """Returns raw (degraded) pair, model-input pair (enhanced if requested), stats and meta."""
    D = PairData.get(p)
    clean = D["im"]
    keys = ("rho", "contrast", "clip", "psnr", "ssim")
    if kind == "clean":
        st = [image_stats(clean[v], clean[v]) for v in (0, 1)]
        return clean, clean, {k: float(np.mean([s[k] for s in st])) for k in keys}, "", "-"
    exp_dir = exposure_direction(p["pair_id"], seed) if kind == "exposure" else "-"
    raw = list(clean)
    views = [1] if sym == "one" else [0, 1]                 # view index 1 == "view 2"
    for v in views:
        raw[v], _ = degrade(clean[v], kind, level, rng_for(p["pair_id"], kind, level, v, seed),
                            depth_filled=D["filled"][v], exp_dir=exp_dir)
    inputs, meta = list(raw), []
    if enh == "matched":
        for v in (0, 1):                                    # the system cannot know which view is degraded
            inputs[v], m = enhance(raw[v], kind)
            meta.append(m)
    st = [image_stats(inputs[v], clean[v]) for v in views]
    stats = {k: float(np.mean([s[k] for s in st])) for k in keys}
    return tuple(raw), tuple(inputs), stats, json.dumps(meta) if meta else "", exp_dir


def run_model(model, p, raw, inputs, seed, need_select, thr):
    D = PairData.get(p)
    o = model(inputs[0], inputs[1], D["K"])
    t0 = time.perf_counter()
    Kf, focal_ratio = fit_focal(o["X11"], o["C1"], o["K"], thr)       # intrinsics consistent with the prediction
    pp = pnp_pose(o["X21"], o["C2"], Kf, thr, seed=seed)
    t_pnp = time.perf_counter() - t0
    rot, tr = pose_errors(pp["R"], pp["t"], D["R"], D["t"])
    pk = pnp_pose(o["X21"], o["C2"], o["K"], thr, seed=seed)           # proposal's original protocol: known K
    rot_k, tr_k = pose_errors(pk["R"], pk["t"], D["R"], D["t"])
    dm = depth_metrics(o["X11"][..., 2], model_depth(model.name, D["depth"][0]))
    t0 = time.perf_counter()
    clean1, clean2 = model_image(model.name, D["im"][0]), model_image(model.name, D["im"][1])
    args = (o["X11"], o["X21"], o["C1"], o["C2"], pp["R"], pp["t"], Kf, thr)
    rc_o = reprojection_consistency(clean1, clean2, *args)
    same = np.array_equal(inputs[0], D["im"][0]) and np.array_equal(inputs[1], D["im"][1])
    rc_d = rc_o if same else reprojection_consistency(o["A1"], o["A2"], *args)
    rc_s = dict(P=np.nan, cov=np.nan)
    if need_select:                                           # enhanced geometry scored on the raw degraded images
        rc_s = reprojection_consistency(model_image(model.name, raw[0]), model_image(model.name, raw[1]), *args)
    t_P = time.perf_counter() - t0
    row = dict(rot_err=rot, trans_err=tr, max_err=max(rot, tr), focal_ratio=focal_ratio,
               rot_err_knownK=rot_k, trans_err_knownK=tr_k, max_err_knownK=max(rot_k, tr_k),
               pnp_ok=int(pp["ok"]), pnp_points=pp["n_points"],
               pnp_inliers=pp["n_inliers"], pnp_fallback=int(pp["fallback"]), **dm,
               P_oracle=rc_o["P"], P12_oracle=rc_o["P12"], P21_oracle=rc_o["P21"], cov_oracle=rc_o["cov"],
               P_deploy=rc_d["P"], P12_deploy=rc_d["P12"], P21_deploy=rc_d["P21"], cov_deploy=rc_d["cov"],
               P_select=rc_s["P"], cov_select=rc_s["cov"],
               conf_mean=float(np.mean([o["C1"].mean(), o["C2"].mean()])),
               conf_median=float(np.median(np.concatenate([o["C1"].ravel(), o["C2"].ravel()]))),
               head_rot_err=np.nan, head_trans_err=np.nan, t_infer=o["t_infer"], t_pnp=t_pnp, t_P=t_P)
    if "head_R" in o:
        row["head_rot_err"], row["head_trans_err"] = pose_errors(o["head_R"], o["head_t"], D["R"], D["t"])
    return row


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {(r["model"], r["pair_id"], r["deg"], r["level"], r["sym"], r["seed"], r["enh"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["clean", "degrade", "enhance"])
    ap.add_argument("--models", default=",".join(C.MODELS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    names = a.models.split(",")
    os.makedirs(f"{C.RESULTS}/raw", exist_ok=True)
    out = f"{C.RESULTS}/raw/{a.stage}__{'-'.join(names)}.csv"
    done = done_keys(out)
    conds = conditions(a.stage, manifest.load())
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
    t_start, n_done = time.time(), 0
    for ci, (p, kind, level, sym, seed, enh) in enumerate(conds):
        todo = [n for n in names if (n, p["pair_id"], kind, str(level), sym, str(seed), enh) not in done]
        if not todo:
            continue
        try:
            t0 = time.perf_counter()
            raw, inputs, stats, meta, exp_dir = make_inputs(p, kind, level, sym, seed, enh)
            t_prep = time.perf_counter() - t0
            for n in todo:
                r = run_model(models[n], p, raw, inputs, seed, need_select=(enh != "none"), thr=thr[n])
                r.update(stage=a.stage, model=n, pair_id=p["pair_id"], seq=p["short"], category=p["category"],
                         baseline=p["baseline"], deg=kind, level=level, sym=sym, seed=seed, enh=enh, exp_dir=exp_dir,
                         enh_meta=meta, t_prep=t_prep, **stats)
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
            f.flush()
        except Exception:
            traceback.print_exc()
            with open(f"{C.LOGS}/failures_{a.stage}.txt", "a") as ff:
                ff.write(f"{p['pair_id']} {kind} {level} {sym} {seed} {enh}\n{traceback.format_exc()}\n")
            continue
        n_done += 1
        if n_done % 25 == 0:
            el = time.time() - t_start
            print(f"[{a.stage} {'-'.join(names)}] {ci + 1}/{len(conds)} conditions, {el / n_done:.2f} s/cond", flush=True)
    f.close()
    print("finished", a.stage, names, flush=True)


if __name__ == "__main__":
    main()
