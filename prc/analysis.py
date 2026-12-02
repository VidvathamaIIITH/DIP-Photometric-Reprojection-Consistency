"""All tables, statistics and advance-prediction verdicts, computed from results/raw/*.csv only.
Writes results/tables/*.csv (+ .tex) and results/predictions.json. Decision rules were fixed before any result was seen:
  (i)   exposure clipping hurts all models: for every model, AUC@10 at exposure level 4 is below clean with the 95%
        pair-bootstrap CI of the difference entirely below 0.
  (ii)  under haze and low light (level 4): mean confidence stays >= 80% of its clean value, oracle P rises above clean,
        and AUROC(deployable P) > AUROC(confidence) for flagging failures (rotation error > 10 deg); each part reported.
        Testable only with >= 10 failures per model; the secondary failure definition (max(rot, trans) > 20 deg, also
        fixed before results) is reported alongside.
  (iii) rho "predicts" failure for a degradation type if |Spearman(rho, max error)| >= 0.2 with p < 0.05; the prediction
        holds for a model if this is true for blur and noise and false for exposure and haze.
  (iv)  P-guided selection beats always-enhance: AUC@10(P-guided) > AUC@10(always); significant if the paired CI of the
        difference excludes 0."""
import glob, json, os
import numpy as np
import pandas as pd
from . import config as C
from .geometry import pose_auc
from .stats import auroc, spearman

TAB = f"{C.RESULTS}/tables"
NUM = ["level", "seed", "rot_err", "trans_err", "max_err", "focal_ratio", "rot_err_knownK", "trans_err_knownK", "max_err_knownK", "pnp_ok", "pnp_points", "pnp_inliers", "pnp_fallback", "absrel",
       "d125", "n_depth", "P_oracle", "P12_oracle", "P21_oracle", "cov_oracle", "P_deploy", "P12_deploy", "P21_deploy",
       "cov_deploy", "P_select", "cov_select", "conf_mean", "conf_median", "head_rot_err", "head_trans_err", "rho",
       "contrast", "clip", "psnr", "ssim", "t_infer", "t_pnp", "t_P", "t_prep"]
MODEL_NAME = {"dust3r": "DUSt3R", "mast3r": "MASt3R", "vggt": "VGGT"}
DEG_NAME = {"exposure": "Exposure", "noise": "Noise", "motion_blur": "Motion blur", "low_light": "Low light", "haze": "Haze"}


def load():
    fs = sorted(glob.glob(f"{C.RESULTS}/raw/*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for c in NUM:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates(["stage", "model", "pair_id", "deg", "level", "sym", "seed", "enh"])
    return df


# ---------------------------------------------------------------- bootstrap on per-pair arrays
def _groups(d, cols):
    return [tuple(g[c].to_numpy() for c in cols) for _, g in d.groupby("pair_id")]


def boot(d, cols, fn, n=C.N_BOOT, seed=0):
    """fn(*concatenated column arrays) -> float. Resample pairs with replacement."""
    G = _groups(d, cols)
    cat = lambda gs: [np.concatenate([g[i] for g in gs]) for i in range(len(cols))]
    est = fn(*cat(G))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(G), len(G))
        vals.append(fn(*cat([G[i] for i in idx])))
    vals = np.asarray(vals, np.float64)
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan))
    return float(est), float(lo), float(hi)


def boot_paired(d1, d2, cols, fn, n=C.N_BOOT, seed=0):
    """CI of fn(d2) - fn(d1) where both frames cover the same pairs; pairs are resampled jointly."""
    keys = sorted(set(d1.pair_id) & set(d2.pair_id))
    g1 = {k: tuple(g[c].to_numpy() for c in cols) for k, g in d1.groupby("pair_id") if k in keys}
    g2 = {k: tuple(g[c].to_numpy() for c in cols) for k, g in d2.groupby("pair_id") if k in keys}
    cat = lambda G, ks: [np.concatenate([G[k][i] for k in ks]) for i in range(len(cols))]
    est = fn(*cat(g2, keys)) - fn(*cat(g1, keys))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ks = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        vals.append(fn(*cat(g2, ks)) - fn(*cat(g1, ks)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


A10 = lambda e: pose_auc(e, [10])[10]
A5 = lambda e: pose_auc(e, [5])[5]
A20 = lambda e: pose_auc(e, [20])[20]


def save(df, name, floatfmt="%.4f"):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(f"{TAB}/{name}.csv", index=False, float_format=floatfmt)


# ---------------------------------------------------------------- tables
def table_clean(df):
    d = df[df.stage == "clean"]
    rows = []
    for m in C.MODELS:
        for bl in ["all"] + list(C.BASELINES):
            x = d[(d.model == m) & ((d.baseline == bl) if bl != "all" else True)]
            a10 = boot(x, ["max_err"], A10)
            r = dict(model=m, baseline=bl, n_pairs=x.pair_id.nunique(), AUC5=A5(x.max_err.to_numpy()), AUC10=a10[0],
                     AUC10_lo=a10[1], AUC10_hi=a10[2], AUC20=A20(x.max_err.to_numpy()),
                     rotAUC5=A5(x.rot_err.to_numpy()), rotAUC10=A10(x.rot_err.to_numpy()), rotAUC20=A20(x.rot_err.to_numpy()),
                     rot_med=x.rot_err.median(), trans_med=x.trans_err.median(),
                     knownK_AUC10=A10(x.max_err_knownK.to_numpy()), knownK_trans_med=x.trans_err_knownK.median(),
                     focal_ratio_med=x.focal_ratio.median(), absrel=x.absrel.mean(), d125=x.d125.mean(),
                     P=x.P_oracle.mean(), cov=x.cov_oracle.mean(), conf=x.conf_mean.mean(), pnp_fail=1 - x.pnp_ok.mean())
            if m == "vggt":
                he = np.maximum(x.head_rot_err, x.head_trans_err).to_numpy()
                r.update(head_AUC5=A5(he), head_AUC10=A10(he), head_AUC20=A20(he))
            rows.append(r)
    t = pd.DataFrame(rows)
    save(t, "T1_clean_baseline")
    cat = []
    for m in C.MODELS:
        for c in sorted(d.category.unique()):
            x = d[(d.model == m) & (d.category == c)]
            cat.append(dict(model=m, category=c, n_pairs=x.pair_id.nunique(), AUC10=A10(x.max_err.to_numpy()),
                            rotAUC10=A10(x.rot_err.to_numpy()),
                            absrel=x.absrel.mean(), P=x.P_oracle.mean()))
    save(pd.DataFrame(cat), "T1b_clean_by_category")
    return t


def degrade_frame(df):
    """Degradation-stage rows plus the clean rows of the same 60 pairs as level 0 (shared by both symmetries)."""
    d = df[df.stage == "degrade"].copy()
    pids = set(d.pair_id)
    c = df[(df.stage == "clean") & df.pair_id.isin(pids)].copy()
    return d, c


def table_degrade(df):
    d, c = degrade_frame(df)
    rows = []
    for m in C.MODELS:
        cm = c[c.model == m]
        for k in C.DEGRADATIONS:
            for s in C.SYMMETRY:
                for lv in [0] + C.LEVELS:
                    x = cm if lv == 0 else d[(d.model == m) & (d.deg == k) & (d.sym == s) & (d.level == lv)]
                    if len(x) == 0:
                        continue
                    a10 = boot(x, ["max_err"], A10, n=300)
                    rows.append(dict(model=m, deg=k, sym=s, level=lv, n=len(x), AUC5=A5(x.max_err.to_numpy()),
                                     AUC10=a10[0], AUC10_lo=a10[1], AUC10_hi=a10[2], AUC20=A20(x.max_err.to_numpy()),
                                     rotAUC10=A10(x.rot_err.to_numpy()), rot_med=x.rot_err.median(),
                                     trans_med=x.trans_err.median(), fail_rate=(x.rot_err > C.FAIL_ROT_DEG).mean(),
                                     absrel=x.absrel.mean(), P_oracle=x.P_oracle.mean(), P_deploy=x.P_deploy.mean(),
                                     cov=x.cov_deploy.mean(), conf=x.conf_mean.mean(), psnr=x.psnr.replace(np.inf, np.nan).mean(),
                                     ssim=x.ssim.mean(), rho=x.rho.mean(), contrast=x.contrast.mean(), clip=x["clip"].mean(),
                                     pnp_fail=1 - x.pnp_ok.mean()))
    t = pd.DataFrame(rows)
    save(t, "T2_degradation")
    return t


SIGNALS = {"P_deploy": 1, "P_oracle": 1, "conf_mean": -1, "cov_deploy": -1}   # sign: +1 = higher means worse


def table_detection(df):
    d, _ = degrade_frame(df)
    rows = []
    for m in C.MODELS:
        for k in ["all"] + C.DEGRADATIONS:
            x = d[(d.model == m) & ((d.deg == k) if k != "all" else True)]
            fail = (x.rot_err > C.FAIL_ROT_DEG).astype(int)
            fail2 = (x.max_err > C.FAIL_MAX_DEG).astype(int)
            r = dict(model=m, deg=k, n=len(x), n_fail=int(fail.sum()), fail_rate=fail.mean(),
                     n_fail2=int(fail2.sum()), fail2_rate=fail2.mean())
            for sname, sg in SIGNALS.items():
                est, lo, hi = boot(x.assign(fail=fail), [sname, "fail"], lambda s, f, sg=sg: auroc(sg * s, f), n=300)
                e2, l2, h2 = boot(x.assign(fail=fail2), [sname, "fail"], lambda s, f, sg=sg: auroc(sg * s, f), n=300)
                rs, p = spearman(x[sname], x.rot_err)
                rs2, p2 = spearman(x[sname], x.max_err)
                r.update({f"AUROC_{sname}": est, f"AUROC_{sname}_lo": lo, f"AUROC_{sname}_hi": hi,
                          f"AUROC2_{sname}": e2, f"AUROC2_{sname}_lo": l2, f"AUROC2_{sname}_hi": h2,
                          f"spearman_{sname}": rs, f"spearman_{sname}_p": p,
                          f"spearman_max_{sname}": rs2, f"spearman_max_{sname}_p": p2})
            rows.append(r)
    t = pd.DataFrame(rows)
    save(t, "T3_failure_detection")
    return t


def table_explain(df):
    d, _ = degrade_frame(df)
    rows = []
    for m in C.MODELS:
        for k in ["all"] + C.DEGRADATIONS:
            x = d[(d.model == m) & ((d.deg == k) if k != "all" else True)]
            r = dict(model=m, deg=k, n=len(x))
            for s in ["rho", "contrast", "clip"]:
                rs, p = spearman(x[s], x.max_err)
                r.update({f"r_{s}": rs, f"p_{s}": p})
            rows.append(r)
    t = pd.DataFrame(rows)
    save(t, "T4_explanation")
    return t


def selection_frame(df):
    raw = df[df.stage == "degrade"]
    enh = df[df.stage == "enhance"]
    key = ["model", "pair_id", "deg", "level", "sym", "seed"]
    m = raw[key + ["max_err", "rot_err", "P_deploy"]].merge(
        enh[key + ["max_err", "rot_err", "P_select", "P_deploy"]], on=key, suffixes=("_raw", "_enh"))
    m["choose_enh"] = m.P_select < m.P_deploy_raw               # both scored on the raw degraded images
    m["err_never"] = m.max_err_raw
    m["err_always"] = m.max_err_enh
    m["err_P"] = np.where(m.choose_enh, m.max_err_enh, m.max_err_raw)
    m["err_oracle"] = np.minimum(m.max_err_raw, m.max_err_enh)
    return m


def table_selection(df):
    m = selection_frame(df)
    rows = []
    for mod in C.MODELS:
        for k in ["all"] + list(C.ENHANCE_FOR):
            x = m[(m.model == mod) & ((m.deg == k) if k != "all" else True)]
            if len(x) == 0:
                continue
            r = dict(model=mod, deg=k, n=len(x), frac_P_chooses_enh=x.choose_enh.mean())
            for s in ["never", "always", "P", "oracle"]:
                est, lo, hi = boot(x, [f"err_{s}"], A10, n=300)
                r.update({f"AUC10_{s}": est, f"AUC10_{s}_lo": lo, f"AUC10_{s}_hi": hi})
            dif = boot(x.assign(dd=0), ["err_P", "err_always"], lambda a, b: A10(a) - A10(b), n=300)
            r.update(P_minus_always=dif[0], P_minus_always_lo=dif[1], P_minus_always_hi=dif[2])
            rows.append(r)
    t = pd.DataFrame(rows)
    save(t, "T5_enhancement_selection")
    lv = []
    for mod in C.MODELS:
        for k in C.ENHANCE_FOR:
            for l in C.LEVELS:
                x = m[(m.model == mod) & (m.deg == k) & (m.level == l)]
                if len(x):
                    lv.append(dict(model=mod, deg=k, level=l, **{f"AUC10_{s}": A10(x[f"err_{s}"].to_numpy())
                                                                 for s in ["never", "always", "P", "oracle"]},
                                   frac_P_chooses_enh=x.choose_enh.mean()))
    save(pd.DataFrame(lv), "T5b_selection_by_level")
    return t


def table_runtime(df):
    rows = []
    for m in C.MODELS:
        x = df[(df.model == m)]
        rows.append(dict(model=m, n=len(x), t_infer_ms=1e3 * x.t_infer.median(), t_pnp_ms=1e3 * x.t_pnp.median(),
                         t_P_ms=1e3 * x.t_P.median(),
                         t_prep_degrade_ms=1e3 * x[x.stage == "degrade"].t_prep.median(),
                         t_prep_enhance_ms=1e3 * x[x.stage == "enhance"].t_prep.median()))
    t = pd.DataFrame(rows)
    save(t, "T6_runtime", "%.1f")
    return t


# ---------------------------------------------------------------- advance predictions
def predictions(df):
    d, c = degrade_frame(df)
    out = {}
    # (i)
    res = {}
    for m in C.MODELS:
        x4 = d[(d.model == m) & (d.deg == "exposure") & (d.level == 4)]
        xc = c[c.model == m]
        est, lo, hi = boot_paired(xc, x4, ["max_err"], A10)
        over = x4[x4.exp_dir == "over"]
        e2 = boot_paired(xc, over, ["max_err"], A10)
        res[m] = dict(dAUC10_level4=est, ci=[lo, hi], significant_drop=hi < 0, dAUC10_level4_overexposed=e2[0],
                      ci_over=[e2[1], e2[2]])
    out["i_exposure_hurts_all"] = dict(per_model=res, holds=all(r["significant_drop"] for r in res.values()))
    # (ii)
    res = {}
    for m in C.MODELS:
        xc = c[c.model == m]
        r = {}
        for k in ["haze", "low_light"]:
            x4 = d[(d.model == m) & (d.deg == k) & (d.level == 4)]
            r[k] = dict(conf_ratio_l4=float(x4.conf_mean.mean() / xc.conf_mean.mean()),
                        P_oracle_clean=float(xc.P_oracle.mean()), P_oracle_l4=float(x4.P_oracle.mean()))
        x = d[(d.model == m) & d.deg.isin(["haze", "low_light"])]
        fail = (x.rot_err > C.FAIL_ROT_DEG).astype(int)
        fail2 = (x.max_err > C.FAIL_MAX_DEG).astype(int)
        r["n_failures"] = int(fail.sum())
        r["AUROC_P_deploy"] = auroc(x.P_deploy, fail)
        r["AUROC_P_oracle"] = auroc(x.P_oracle, fail)
        r["AUROC_conf"] = auroc(-x.conf_mean, fail)
        r["n_failures_secondary"] = int(fail2.sum())
        r["AUROC2_P_deploy"] = auroc(x.P_deploy, fail2)
        r["AUROC2_P_oracle"] = auroc(x.P_oracle, fail2)
        r["AUROC2_conf"] = auroc(-x.conf_mean, fail2)
        r["testable_primary"] = bool(r["n_failures"] >= 10)
        r["conf_stays_high"] = all(r[k]["conf_ratio_l4"] >= 0.8 for k in ["haze", "low_light"])
        r["oracle_P_rises"] = all(r[k]["P_oracle_l4"] > r[k]["P_oracle_clean"] for k in ["haze", "low_light"])
        r["P_beats_conf"] = bool(np.isfinite(r["AUROC_P_deploy"]) and r["AUROC_P_deploy"] > r["AUROC_conf"])
        r["P_beats_conf_secondary"] = bool(np.isfinite(r["AUROC2_P_deploy"]) and r["AUROC2_P_deploy"] > r["AUROC2_conf"])
        res[m] = r
    out["ii_conf_high_P_beats_conf"] = dict(per_model=res,
                                            holds_conf_high=all(r["conf_stays_high"] for r in res.values()),
                                            holds_P_rises=all(r["oracle_P_rises"] for r in res.values()),
                                            holds_P_beats_conf=all(r["P_beats_conf"] for r in res.values()),
                                            testable_primary=all(r["testable_primary"] for r in res.values()),
                                            holds_P_beats_conf_secondary=all(r["P_beats_conf_secondary"] for r in res.values()))
    # (iii)
    res = {}
    for m in C.MODELS:
        r = {}
        for k in C.DEGRADATIONS:
            x = d[(d.model == m) & (d.deg == k)]
            rs, p = spearman(x.rho, x.max_err)
            r[k] = dict(spearman=rs, p=p, predicts=bool(np.isfinite(rs) and abs(rs) >= 0.2 and p < 0.05))
        r["pattern_holds"] = (r["motion_blur"]["predicts"] and r["noise"]["predicts"]
                              and not r["exposure"]["predicts"] and not r["haze"]["predicts"])
        res[m] = r
    out["iii_rho_blur_noise_only"] = dict(per_model=res, holds=all(r["pattern_holds"] for r in res.values()))
    # (iv)
    m_ = selection_frame(df)
    res = {}
    for m in C.MODELS:
        x = m_[m_.model == m]
        est, lo, hi = boot(x, ["err_P", "err_always"], lambda a, b: A10(a) - A10(b))
        res[m] = dict(AUC10_P=A10(x.err_P.to_numpy()), AUC10_always=A10(x.err_always.to_numpy()),
                      AUC10_never=A10(x.err_never.to_numpy()), AUC10_oracle=A10(x.err_oracle.to_numpy()),
                      diff=est, ci=[lo, hi], beats=est > 0, significant=lo > 0)
    out["iv_P_guided_beats_always"] = dict(per_model=res, holds=all(r["beats"] for r in res.values()),
                                           holds_significantly=all(r["significant"] for r in res.values()))
    json.dump(out, open(f"{C.RESULTS}/predictions.json", "w"), indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
    return out


def main():
    df = load()
    print("rows", len(df), df.groupby(["stage", "model"]).size().to_dict())
    table_clean(df)
    if (df.stage == "degrade").any():
        table_degrade(df); table_detection(df); table_explain(df)
    if (df.stage == "enhance").any():
        table_selection(df)
    table_runtime(df)
    if (df.stage == "degrade").any() and (df.stage == "enhance").any():
        predictions(df)
    print("tables written to", TAB)


if __name__ == "__main__":
    main()
