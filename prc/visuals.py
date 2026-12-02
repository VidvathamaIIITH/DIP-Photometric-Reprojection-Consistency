"""Side-by-side qualitative figures, re-running selected conditions with all intermediate maps kept.
Cases are picked from the results by fixed rules (not by eye):
  V1 where reconstruction breaks first: the degradation pair whose clean MASt3R pose is best, across motion-blur levels.
  V2 confident-but-wrong: among failed runs (rotation error > 10 deg), the one with the highest mean confidence
     relative to the same pair's clean confidence.
  V3 enhancement artefacts: the enhanced run whose pose error grew most relative to the raw degraded input.
  V4 point clouds: the V1 pair, clean vs motion blur level 4, merged view-1 + view-2 points seen from above."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C
from . import manifest
from .analysis import load, MODEL_NAME, DEG_NAME
from .runner import PairData, make_inputs
from .imaging import model_image
from .geometry import fit_focal, pnp_pose, pose_errors
from .consistency import reprojection_consistency
from .calibrate import load_thresholds
from .figures import save, INK

_models = {}


def model(name):
    if name not in _models:
        from .models import load_model
        _models.clear()
        import torch; torch.cuda.empty_cache()
        _models[name] = load_model(name)
    return _models[name]


def run_case(name, p, kind, level, sym, seed, enh):
    thr = load_thresholds()[name]
    raw, inputs, stats, _, _ = make_inputs(p, kind, level, sym, seed, enh)
    D = PairData.get(p)
    m = model(name)
    o = m(inputs[0], inputs[1], D["K"])
    Kf, _ = fit_focal(o["X11"], o["C1"], o["K"], thr)
    pp = pnp_pose(o["X21"], o["C2"], Kf, thr, seed=seed)
    rot, tr = pose_errors(pp["R"], pp["t"], D["R"], D["t"])
    args = (o["X11"], o["X21"], o["C1"], o["C2"], pp["R"], pp["t"], Kf, thr)
    rc_d = reprojection_consistency(o["A1"], o["A2"], *args, keep_maps=True)
    rc_o = reprojection_consistency(model_image(name, D["im"][0]), model_image(name, D["im"][1]), *args, keep_maps=True)
    return dict(o=o, rot=rot, tr=tr, rc_d=rc_d, rc_o=rc_o, thr=thr, raw=raw, inputs=inputs)


def err_img(maps):
    e = np.where(maps["mask"], maps["err"], np.nan)
    return e


def show(ax, img, title, cmap=None, vmin=None, vmax=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, color=INK, fontsize=9.5)
    ax.axis("off")


def v1_breaks_first(df, name="mast3r"):
    c = df[(df.stage == "clean") & (df.model == name)]
    pids = set(df[df.stage == "degrade"].pair_id)
    pid = c[c.pair_id.isin(pids)].sort_values("max_err").pair_id.iloc[0]
    p = next(q for q in manifest.load() if q["pair_id"] == pid)
    fig, axes = plt.subplots(5, 4, figsize=(13, 13))
    for r, lv in enumerate([0, 1, 2, 3, 4]):
        res = run_case(name, p, "clean" if lv == 0 else "motion_blur", lv, "both", 0, "none")
        o = res["o"]
        show(axes[r, 0], o["A1"], f"input view 1 ({'clean' if lv == 0 else f'blur L{lv}'})")
        show(axes[r, 1], np.log(o["C1"]), f"log confidence (mean conf. {o['C1'].mean():.2f})", cmap="viridis", vmin=0, vmax=3)
        show(axes[r, 2], res["rc_o"]["maps12"]["warped"], "view 2 warped into view 1 (clean images)")
        show(axes[r, 3], err_img(res["rc_o"]["maps12"]), f"oracle error, P={res['rc_o']['P']:.3f}, rot {res['rot']:.1f}°, "
             f"trans {res['tr']:.1f}°", cmap="magma", vmin=0, vmax=0.5)
    fig.suptitle(f"V1  {MODEL_NAME[name]} on {pid}: where reconstruction breaks first (motion blur, both views)", color=INK)
    save(fig, "V1_breaks_first")
    return p


def v2_confident_wrong(df):
    d = df[df.stage == "degrade"].copy()
    c = df[df.stage == "clean"].set_index(["model", "pair_id"]).conf_mean
    d["conf_rel"] = d.conf_mean / c.reindex(list(zip(d.model, d.pair_id))).to_numpy()
    f = d[d.rot_err > C.FAIL_ROT_DEG].sort_values("conf_rel", ascending=False)
    if f.empty:
        return
    r = f.iloc[0]
    p = next(q for q in manifest.load() if q["pair_id"] == r.pair_id)
    res = run_case(r.model, p, r.deg, int(r.level), r.sym, int(r.seed), "none")
    cl = run_case(r.model, p, "clean", 0, "-", 0, "none")
    o = res["o"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    for row, (rr, lab) in enumerate([(cl, "clean"), (res, f"{DEG_NAME[r.deg]} L{int(r.level)} ({r.sym} view{'s' if r.sym == 'both' else ''})")]):
        oo = rr["o"]
        show(axes[row, 0], oo["A2"], f"{lab}: input view 2")
        show(axes[row, 1], np.log(oo["C2"]), f"log confidence (mean conf. {oo['C2'].mean():.2f})", cmap="viridis", vmin=0, vmax=3)
        show(axes[row, 2], err_img(rr["rc_d"]["maps12"]), f"deployable error, P={rr['rc_d']['P']:.3f}", cmap="magma", vmin=0, vmax=0.5)
        show(axes[row, 3], err_img(rr["rc_o"]["maps12"]), f"oracle error, P={rr['rc_o']['P']:.3f}; rot {rr['rot']:.1f}°", cmap="magma", vmin=0, vmax=0.5)
    fig.suptitle(f"V2  confident but wrong: {MODEL_NAME[r.model]} on {r.pair_id} keeps {r.conf_rel:.0%} of its clean confidence "
                 f"while rotation error is {r.rot_err:.1f}°", color=INK)
    save(fig, "V2_confident_but_wrong")
    return dict(model=r.model, pair_id=r.pair_id, deg=r.deg, level=int(r.level), sym=r.sym, seed=int(r.seed),
                conf_rel=float(r.conf_rel), rot_err=float(r.rot_err))


def v3_enhancement_artefacts(df):
    raw = df[df.stage == "degrade"]
    enh = df[df.stage == "enhance"]
    if enh.empty:
        return
    key = ["model", "pair_id", "deg", "level", "sym", "seed"]
    m = raw[key + ["max_err"]].merge(enh[key + ["max_err"]], on=key, suffixes=("_raw", "_enh"))
    m["hurt"] = m.max_err_enh - m.max_err_raw
    r = m.sort_values("hurt", ascending=False).iloc[0]
    p = next(q for q in manifest.load() if q["pair_id"] == r.pair_id)
    a = run_case(r.model, p, r.deg, int(r.level), r.sym, int(r.seed), "none")
    b = run_case(r.model, p, r.deg, int(r.level), r.sym, int(r.seed), "matched")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2))
    for row, (rr, lab) in enumerate([(a, "raw degraded"), (b, f"after {C.ENHANCE_FOR[r.deg]}")]):
        show(axes[row, 0], rr["o"]["A2"], f"{lab}: model input view 2")
        show(axes[row, 1], np.log(rr["o"]["C2"]), f"log confidence (mean conf. {rr['o']['C2'].mean():.2f})", cmap="viridis", vmin=0, vmax=3)
        show(axes[row, 2], err_img(rr["rc_o"]["maps12"]), f"oracle error, P={rr['rc_o']['P']:.3f}; rot {rr['rot']:.1f}°, trans {rr['tr']:.1f}°",
             cmap="magma", vmin=0, vmax=0.5)
    fig.suptitle(f"V3  enhancement artefact: {MODEL_NAME[r.model]}, {DEG_NAME[r.deg]} L{int(r.level)}, {r.pair_id}", color=INK)
    save(fig, "V3_enhancement_artefacts")
    return dict(model=r.model, pair_id=r.pair_id, deg=r.deg, level=int(r.level), sym=r.sym, seed=int(r.seed),
                err_raw=float(r.max_err_raw), err_enh=float(r.max_err_enh))


def v4_point_clouds(p, name="mast3r"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (kind, lv, lab) in zip(axes, [("clean", 0, "clean"), ("motion_blur", 4, "motion blur L4 (both views)")]):
        res = run_case(name, p, kind, lv, "both" if lv else "-", 0, "none")
        o = res["o"]
        rng = np.random.default_rng(0)
        for X, Cf, A in [(o["X11"], o["C1"], o["A1"]), (o["X21"], o["C2"], o["A2"])]:
            m = (Cf >= res["thr"]) & np.isfinite(X).all(-1)
            idx = rng.choice(np.flatnonzero(m), min(15000, m.sum()), replace=False)
            P3, col = X.reshape(-1, 3)[idx], A.reshape(-1, 3)[idx]
            ax.scatter(P3[:, 0], P3[:, 2], c=col, s=0.5, linewidths=0)
        ax.set_title(f"{lab}: rot {res['rot']:.1f}°, trans {res['tr']:.1f}°", color=INK)
        ax.set_xlabel("x (camera 1)"); ax.set_aspect("equal")
    axes[0].set_ylabel("z (depth, camera 1)")
    fig.suptitle(f"V4  {MODEL_NAME[name]} point maps of both views seen from above, {p['pair_id']}", color=INK)
    save(fig, "V4_point_clouds")


def main():
    df = load()
    p = v1_breaks_first(df)
    info = dict(v1_pair=p["pair_id"], v2=v2_confident_wrong(df), v3=v3_enhancement_artefacts(df))
    v4_point_clouds(p)
    json.dump(info, open(f"{C.RESULTS}/visual_cases.json", "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
