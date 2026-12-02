"""Part II analysis: restoration bank, image quality vs geometric utility, Assess->Restore routing, and the Verify->Act
gate (risk-coverage). Reads results/raw_frontend/*.csv, results/raw/*.csv (Part I) and results/nriqa/* (Assess stage).
Writes results/tables/T9_*.csv, T10_*.csv, T11_*.csv, results/frontend.json and figures F14-F17."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C
from .analysis import load as load_part1, boot, A10, MODEL_NAME, DEG_NAME, TAB
from .stats import spearman, auroc
from .restore import LABEL, BANK

FAIL_NAV = 20.0          # a pose is unusable for navigation if max(rot, trans-direction) error > 20 deg
UNSAFE_SCAN = 0.25       # a depth frame is unsafe if > 25 % of scan columns place the obstacle > 10 % too far


def load():
    fs = sorted(glob.glob(f"{C.RESULTS}/raw_frontend/frontend__*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d.drop_duplicates(["model", "pair_id", "deg", "level", "method"])
    return d


def candidates(deg):
    return ["none"] + (["matched"] if deg in C.ENHANCE_FOR else []) + BANK.get(deg, []) + (["wiener_est"] if deg == "motion_blur" else [])


# ------------------------------------------------------------------ restoration bank table
def table_bank(d):
    rows = []
    for (m, k, lv, meth), x in d.groupby(["model", "deg", "level", "method"]):
        est, lo, hi = boot(x, ["max_err"], A10, n=300)
        rows.append(dict(model=m, deg=k, level=lv, method=meth, n=len(x), AUC10=est, AUC10_lo=lo, AUC10_hi=hi,
                         rotAUC10=A10(x.rot_err.to_numpy()), absrel=x.absrel.mean(), scan_absrel=x.scan_absrel.mean(),
                         scan_unsafe=x.scan_unsafe.mean(), unsafe_frames=(x.scan_unsafe > UNSAFE_SCAN).mean(),
                         nav_fail=(x.max_err > FAIL_NAV).mean(), psnr=x.psnr.replace(99.0, np.nan).mean(),
                         ssim=x.ssim.mean(), P_deploy=x.P_deploy.mean(), t_restore_ms=1000 * x.t_restore.mean()))
    t = pd.DataFrame(rows)
    raw = t[t.method == "none"].set_index(["model", "deg", "level"])
    key = list(zip(t.model, t.deg, t.level))
    for c in ["AUC10", "absrel", "scan_absrel", "scan_unsafe", "psnr", "ssim", "nav_fail"]:
        t[f"d_{c}"] = t[c].to_numpy() - raw[c].reindex(key).to_numpy()
    t.to_csv(f"{TAB}/T9_restoration_bank.csv", index=False)
    return t


def paired_gain(d, m, k, lv, meth, n=1000):
    """AUC@10(method) - AUC@10(raw) with a pair bootstrap CI (same pairs, same degraded inputs)."""
    a = d[(d.model == m) & (d.deg == k) & (d.level == lv) & (d.method == "none")].set_index("pair_id").max_err
    b = d[(d.model == m) & (d.deg == k) & (d.level == lv) & (d.method == meth)].set_index("pair_id").max_err
    ids = sorted(set(a.index) & set(b.index))
    a, b = a.reindex(ids).to_numpy(), b.reindex(ids).to_numpy()
    est = A10(b) - A10(a)
    rng = np.random.default_rng(0)
    v = [A10(b[i]) - A10(a[i]) for i in (rng.integers(0, len(ids), len(ids)) for _ in range(n))]
    return est, *np.percentile(v, [2.5, 97.5])


def best_methods(t, d):
    """Best restoration per (model, degradation, level) by AUC@10, with the paired CI of its gain over raw."""
    rows = []
    for (m, k, lv), x in t[t.deg != "clean"].groupby(["model", "deg", "level"]):
        b = x.sort_values("AUC10", ascending=False).iloc[0]
        r = x[x.method == "none"].iloc[0]
        g = paired_gain(d, m, k, lv, b.method) if b.method != "none" else (0.0, 0.0, 0.0)
        rows.append(dict(model=m, deg=k, level=lv, best=b.method, AUC10_raw=r.AUC10, AUC10_best=b.AUC10,
                         gain=g[0], gain_lo=g[1], gain_hi=g[2], unsafe_raw=r.scan_unsafe, unsafe_best=b.scan_unsafe,
                         navfail_raw=r.nav_fail, navfail_best=b.nav_fail))
    s = pd.DataFrame(rows)
    s.to_csv(f"{TAB}/T9b_best_restoration.csv", index=False)
    return s


# ------------------------------------------------------------------ figures
def fig_bank(t):
    from .figures import save, INK, MUTED
    degs = C.DEGRADATIONS
    cols = [(k, meth) for k in degs for meth in candidates(k)[1:]]
    cols = [(k, meth) for (k, meth) in cols if ((t.deg == k) & (t.method == meth)).any()]
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.6))
    for ax, lv in zip(axes, [2, 4]):
        M = np.full((3, len(cols)), np.nan)
        for i, m in enumerate(C.MODELS):
            for j, (k, meth) in enumerate(cols):
                q = t[(t.model == m) & (t.deg == k) & (t.level == lv) & (t.method == meth)]
                if len(q):
                    M[i, j] = q.d_AUC10.iloc[0]
        im = ax.imshow(M, cmap="RdBu", vmin=-0.25, vmax=0.25, aspect="auto")
        for i in range(3):
            for j in range(len(cols)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                            color="white" if abs(M[i, j]) > 0.15 else INK)
        ax.set_yticks(range(3)); ax.set_yticklabels([MODEL_NAME[m] for m in C.MODELS])
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{LABEL[meth]}" for k, meth in cols], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(f"Severity {lv}: change in pose AUC@10 vs. raw degraded input (blue = restoration helps)", color=INK, fontsize=11, pad=24)
        ax.grid(False)
        x0 = -0.5
        for k in degs:
            n = sum(1 for (kk, _) in cols if kk == k)
            ax.axvline(x0 + n, color="white", lw=3)
            ax.text(x0 + n / 2, -0.75, DEG_NAME[k], ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
            x0 += n
    fig._legend_top = True
    fig.subplots_adjust(left=0.07, right=0.9, top=0.9, bottom=0.17, hspace=0.95)
    cax = fig.add_axes([0.92, 0.25, 0.012, 0.5])
    fig.colorbar(im, cax=cax, label="Δ AUC@10")
    save(fig, "F14_restoration_bank")


def fig_quality_vs_utility(t):
    from .figures import save, COL, MK, INK, MUTED
    x = t[(t.method != "none") & (t.deg != "clean")].dropna(subset=["d_psnr", "d_AUC10"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, (c, lab) in zip(axes, [("d_psnr", "Δ PSNR vs. raw (dB)"), ("d_ssim", "Δ SSIM vs. raw")]):
        for m in C.MODELS:
            q = x[x.model == m]
            ax.scatter(q[c], q.d_AUC10, color=COL[m], marker=MK[m], s=28, alpha=0.8, label=MODEL_NAME[m])
        r, p = spearman(x[c], x.d_AUC10)
        ax.axhline(0, color=MUTED, lw=1); ax.axvline(0, color=MUTED, lw=1)
        ax.set_xlabel(lab); ax.set_ylabel("Δ pose AUC@10 vs. raw")
        ax.set_title(f"Spearman r = {r:+.2f} (p = {p:.2g}), {len(x)} method × condition × model", color=INK, fontsize=10.5)
    axes[0].legend(fontsize=9)
    save(fig, "F15_quality_vs_utility")
    return dict(spearman_psnr=list(spearman(x.d_psnr, x.d_AUC10)), spearman_ssim=list(spearman(x.d_ssim, x.d_AUC10)),
                frac_psnr_up_auc_down=float(((x.d_psnr > 0) & (x.d_AUC10 < 0)).mean()))


# ------------------------------------------------------------------ selection among all candidates (Verify-guided)
def selection(d, assess=None):
    """Policies per (model, pair, deg, level): raw; best fixed method per degradation (chosen on the other fold);
    P-guided over all candidates of the TRUE degradation (lowest P on the raw images); Assess-routed (detector type ->
    that type's fold-best method; P-guided within the detected type); and the GT oracle."""
    pairs = sorted(d.pair_id.unique())
    fold = {p: (i % 2) for i, p in enumerate(pairs)}        # deterministic pair-disjoint 2-fold split
    if assess is not None and "fold" in assess:
        fold = assess["fold"]
    x = d[d.deg != "clean"].copy()
    x["fold"] = x.pair_id.map(fold)
    rows = []
    for (m, k, lv), g in x.groupby(["model", "deg", "level"]):
        cand = candidates(k)
        piv = g.pivot_table(index="pair_id", columns="method", values="max_err")
        pr = g.pivot_table(index="pair_id", columns="method", values="P_rawimg")
        sc = g.pivot_table(index="pair_id", columns="method", values="scan_unsafe")
        piv, pr, sc = piv[[c for c in cand if c in piv]], pr[[c for c in cand if c in pr]], sc[[c for c in cand if c in sc]]
        fo = piv.index.map(fold).to_numpy()
        best_fixed = {}
        for f in (0, 1):          # method chosen on the other fold
            tr = piv[fo != f]
            best_fixed[f] = max(tr.columns, key=lambda c: A10(tr[c].to_numpy()))
        fixed = np.array([piv.loc[p, best_fixed[fold[p]]] for p in piv.index])
        fixed_sc = np.array([sc.loc[p, best_fixed[fold[p]]] for p in piv.index])
        pchoice = pr.idxmin(axis=1)
        pg = np.array([piv.loc[p, pchoice[p]] for p in piv.index])
        pg_sc = np.array([sc.loc[p, pchoice[p]] for p in piv.index])
        orc = piv.min(axis=1).to_numpy()
        r = dict(model=m, deg=k, level=lv, n=len(piv), AUC10_raw=A10(piv["none"].to_numpy()), AUC10_fixed=A10(fixed),
                 AUC10_Pguided=A10(pg), AUC10_oracle=A10(orc), unsafe_raw=sc["none"].mean(), unsafe_fixed=fixed_sc.mean(),
                 unsafe_Pguided=pg_sc.mean(), fixed_methods=f"{best_fixed[0]}/{best_fixed[1]}",
                 P_choice_raw=float((pchoice == "none").mean()))
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(f"{TAB}/T10_frontend_selection.csv", index=False)
    return s


def routing(d, sel):
    """Assess -> Restore: the detector's out-of-fold type for both views selects that type's fold-best fixed method;
    if the detector is wrong on either view, the raw input is used (the routed method was not run on that degradation)."""
    f = f"{C.RESULTS}/nriqa/predictions_subset.csv"
    if not os.path.exists(f):
        return {}
    pr = pd.read_csv(f)
    pr = pr[pr.deg != "clean"]
    ok = pr.assign(ok=pr.pred_deg == pr.deg).groupby(["pair_id", "deg", "level"]).ok.all()
    pairs = sorted(d.pair_id.unique())
    fold = {p: i % 2 for i, p in enumerate(pairs)}
    out = {"type_acc_subset": float(ok.mean()), "n_frames": int(len(ok)), "auc_routed": {}}
    for m in C.MODELS:
        aucs = []
        for (k, lv), g in d[(d.model == m) & (d.deg != "clean")].groupby(["deg", "level"]):
            piv = g.pivot_table(index="pair_id", columns="method", values="max_err")
            piv = piv[[c for c in candidates(k) if c in piv]]
            fo = piv.index.map(fold).to_numpy()
            best = {ff: max(piv.columns, key=lambda c: A10(piv[fo != ff][c].to_numpy())) for ff in (0, 1)}
            e = [piv.loc[p, best[fold[p]]] if ok.get((p, k, lv), False) else piv.loc[p, "none"] for p in piv.index]
            aucs.append(A10(np.asarray(e)))
        out["auc_routed"][m] = float(np.mean(aucs))
    return out


def assess_timing(n=20):
    """Wall-clock time of the no-reference assessment (features + PSF + forest) on n frames, CPU."""
    import time
    from . import manifest
    from .runner import PairData
    from .degrade import degrade, rng_for
    try:
        from .nriqa import assess
    except Exception:
        return float("nan")
    p = [q for q in manifest.load() if q["degrade_set"]][0]
    D = PairData.get(p)
    ims = [degrade(D["im"][0], k, 2, rng_for(p["pair_id"], k, 2, 0, 0), depth_filled=D["filled"][0])[0]
           for k in C.DEGRADATIONS for _ in range(n // len(C.DEGRADATIONS))]
    assess(ims[0])
    t0 = time.perf_counter()
    for im in ims:
        assess(im)
    return 1000 * (time.perf_counter() - t0) / len(ims)


# ------------------------------------------------------------------ Verify -> Act: risk-coverage gate (Part I runs)
def logistic_fit(X, y, l2=1e-2, iters=300):
    """Plain L2-regularised logistic regression by Newton's method (features standardised by the caller)."""
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        z = np.clip(Xb @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = Xb.T @ (p - y) + l2 * np.r_[0, w[1:]]
        Hs = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.diag(np.r_[0, np.ones(len(w) - 1)])
        step = np.linalg.solve(Hs, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def risk_coverage(score, fail):
    """Accept the runs with the lowest suspicion first; risk = failure rate among accepted runs."""
    o = np.argsort(score, kind="stable")
    f = np.asarray(fail, float)[o]
    cov = np.arange(1, len(f) + 1) / len(f)
    risk = np.cumsum(f) / np.arange(1, len(f) + 1)
    return cov, risk, float(np.mean(risk))          # AURC: area under the risk-coverage curve


def gate(df1):
    d = df1[df1.stage == "degrade"].copy()
    pairs = sorted(d.pair_id.unique())
    fold = {p: i % 2 for i, p in enumerate(pairs)}
    d["fold"] = d.pair_id.map(fold)
    d["fail"] = (d.max_err > FAIL_NAV).astype(int)
    feats = ["conf_mean", "cov_deploy", "P_deploy"]
    out, curves = {}, {}
    for m in C.MODELS:
        x = d[d.model == m].dropna(subset=feats + ["max_err"])
        sig = {"confidence": -x.conf_mean.to_numpy(), "coverage": -x.cov_deploy.to_numpy(), "deployable P": x.P_deploy.to_numpy()}
        comb = np.zeros(len(x))
        X = np.c_[np.log(x.conf_mean), x.cov_deploy, x.P_deploy, x.P_deploy * x.cov_deploy]
        for f in (0, 1):
            tr, te = x.fold.to_numpy() != f, x.fold.to_numpy() == f
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
            w = logistic_fit((X[tr] - mu) / sd, x.fail.to_numpy()[tr])
            comb[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
        sig["combined gate (CV)"] = comb
        res = {}
        for nme, s in sig.items():
            cv, rk, aurc = risk_coverage(s, x.fail)
            res[nme] = dict(AURC=aurc, AUROC=auroc(s, x.fail), risk_at_05=float(rk[int(0.05 * len(rk)) - 1]),
                            risk_at_80=float(rk[int(0.8 * len(rk)) - 1]),
                            risk_at_50=float(rk[int(0.5 * len(rk)) - 1]))
            curves[(m, nme)] = (cv, rk)
        res["base_rate"] = float(x.fail.mean())
        res["oracle_AURC"] = risk_coverage(x.max_err.to_numpy(), x.fail)[2]
        out[m] = res
    rows = [dict(model=m, signal=s, **v) for m, r in out.items() for s, v in r.items() if isinstance(v, dict)]
    pd.DataFrame(rows).to_csv(f"{TAB}/T11_gate_risk_coverage.csv", index=False)
    fig_gate(curves, out)
    return out


def fig_gate(curves, out):
    from .figures import save, INK, MUTED, legend_top
    cols = {"confidence": "#eb6834", "coverage": "#c98500", "deployable P": "#2a78d6", "combined gate (CV)": "#1f1f1e"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, m in zip(axes, C.MODELS):
        for s, col in cols.items():
            cv, rk = curves[(m, s)]
            ax.plot(cv, rk, color=col, lw=2, label=f"{s}")
        ax.axhline(out[m]["base_rate"], color=MUTED, ls=":", lw=1)
        ax.set_title(f"{MODEL_NAME[m]} (AURC: " + ", ".join(f"{out[m][s]['AURC']:.3f}" for s in cols) + ")", color=INK, fontsize=9.5)
        ax.set_xlabel("coverage: fraction of frames the robot accepts")
    axes[0].set_ylabel(f"risk: accepted frames with pose error > {FAIL_NAV:g}°")
    legend_top(fig, axes[0], ncol=4)
    save(fig, "F16_gate_risk_coverage")


def main():
    os.makedirs(TAB, exist_ok=True)
    d = load()
    print("front-end rows", len(d), d.groupby("model").size().to_dict())
    t = table_bank(d)
    best = best_methods(t, d)
    info = dict(n_rows=len(d), quality_vs_utility=fig_quality_vs_utility(t))
    fig_bank(t)
    sel = selection(d)
    info["selection"] = sel.groupby("model")[["AUC10_raw", "AUC10_fixed", "AUC10_Pguided", "AUC10_oracle",
                                               "unsafe_raw", "unsafe_fixed", "unsafe_Pguided"]].mean().to_dict("index")
    info["gate"] = gate(load_part1())
    info["routing"] = routing(d, sel)
    info["assess_ms"] = assess_timing()
    json.dump(info, open(f"{C.RESULTS}/frontend.json", "w"), indent=1, default=float)
    print(best.round(3).to_string())
    print(json.dumps(info["selection"], indent=1, default=float))


if __name__ == "__main__":
    main()
