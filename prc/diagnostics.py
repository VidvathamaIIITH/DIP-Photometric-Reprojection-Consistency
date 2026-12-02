"""Post-hoc diagnostics of the failure-detection result (added after the degradation results were seen; reported as
such). Two questions:
  1. Where do the rotation failures come from? Per-pair failure rates against the scene's planarity, measured from
     ground-truth depth of view 1 (RMS distance to the best-fit plane, relative to the median depth).
  2. Is P blind to them, or only confounded by scene content? AUROC of the change of P, confidence and coverage
     relative to the same pair's clean run (not deployable: it needs the clean run) and AUROC within each pair,
     averaged over pairs that have both failed and successful runs. VGGT's camera head on PnP failures.
Writes results/tables/T7_*.csv, results/diagnostics.json and figure F11."""
import json
import numpy as np
import pandas as pd
from . import config as C
from . import manifest, tum
from .analysis import load, TAB, MODEL_NAME
from .stats import auroc, spearman


def planarity(p):
    """RMS distance of view-1 GT points to their least-squares plane, divided by the median depth."""
    fr = manifest.frame_of(p, 1)
    _, d = tum.load_frame(p["seq"], fr)
    K, _ = tum.camera(p["seq"])
    X = tum.backproject(d, K).reshape(-1, 3)
    X = X[np.isfinite(X).all(1)]
    X = X[np.random.default_rng(0).choice(len(X), min(len(X), 50000), replace=False)]
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, full_matrices=False)[1]
    rms = s[-1] / np.sqrt(len(X))
    return float(rms / np.median(X[:, 2]))


def main():
    df = load()
    d = df[df.stage == "degrade"].copy()
    c = df[df.stage == "clean"].set_index(["model", "pair_id"])
    pairs = {p["pair_id"]: p for p in manifest.load() if p["degrade_set"]}
    plan = pd.Series({k: planarity(p) for k, p in pairs.items()}, name="planarity")
    d["fail"] = d.rot_err > C.FAIL_ROT_DEG
    key = list(zip(d.model, d.pair_id))
    for col in ["P_oracle", "P_deploy", "conf_mean", "cov_deploy"]:
        d[f"d_{col}"] = d[col] - c[col].reindex(key).to_numpy()
    out, per_pair = {}, []
    for m, g in d.groupby("model"):
        pp = g.groupby("pair_id").agg(fail_rate=("fail", "mean"), seq=("seq", "first"), category=("category", "first"),
                                      baseline=("baseline", "first"))
        pp["planarity"] = plan.reindex(pp.index)
        pp["model"] = m
        per_pair.append(pp.reset_index())
        f = g[g.fail]
        r = dict(n_fail=int(g.fail.sum()), n_fail_pairs=int((pp.fail_rate > 0).sum()),
                 top3_pairs_share=float(f.pair_id.value_counts().head(3).sum() / max(len(f), 1)),
                 fail_by_seq={k: int(v) for k, v in f.seq.value_counts().items()},
                 spearman_planarity_failrate=list(spearman(pp.planarity, pp.fail_rate)))
        # pooled AUROC, raw score vs change relative to the same pair's clean run
        sig = {"P_oracle": 1, "P_deploy": 1, "conf_mean": -1, "cov_deploy": -1}
        for s, sg in sig.items():
            r[f"AUROC_{s}"] = auroc(sg * g[s], g.fail)
            r[f"AUROC_delta_{s}"] = auroc(sg * g[f"d_{s}"], g.fail)
            within = [auroc(sg * h[s], h.fail) for _, h in g.groupby("pair_id") if 0 < h.fail.sum() < len(h)]
            r[f"AUROC_within_pair_{s}"] = float(np.nanmean(within)) if within else np.nan
            r["n_pairs_within"] = len(within)
        if m == "vggt":
            r["head_rot_med_on_pnp_failures"] = float(f.head_rot_err.median())
            r["pnp_rot_med_on_pnp_failures"] = float(f.rot_err.median())
            r["head_fail_rate"] = float((g.head_rot_err > C.FAIL_ROT_DEG).mean())
            r["pnp_fail_rate"] = float(g.fail.mean())
        out[m] = r
    pp = pd.concat(per_pair, ignore_index=True)
    pp.to_csv(f"{TAB}/T7_per_pair_failures.csv", index=False)
    rows = [{"model": m, **{k: v for k, v in r.items() if not isinstance(v, (dict, list))},
             "rho_planarity": r["spearman_planarity_failrate"][0], "p_planarity": r["spearman_planarity_failrate"][1]}
            for m, r in out.items()]
    pd.DataFrame(rows).to_csv(f"{TAB}/T7_diagnostics.csv", index=False)
    out["planarity"] = plan.sort_values().round(5).to_dict()
    json.dump(out, open(f"{C.RESULTS}/diagnostics.json", "w"), indent=1, default=float)
    figure(pp, d)
    print(pd.DataFrame(rows).round(3).to_string())


def figure(pp, d):
    import matplotlib.pyplot as plt
    from .figures import save, COL, MK, INK, MUTED
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    for m in C.MODELS:
        q = pp[pp.model == m]
        ax.scatter(q.planarity * 100, q.fail_rate * 100, s=30, color=COL[m], marker=MK[m], label=MODEL_NAME[m], alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("scene non-planarity: RMS distance to best plane / median depth (%)")
    ax.set_ylabel("runs with rotation error > 10° (%)")
    ax.set_title("Per-pair failure rate vs scene planarity (60 pairs)", color=INK, fontsize=11)
    ax.legend(fontsize=9)
    ax = axes[1]
    pid = d[d.rot_err > C.FAIL_ROT_DEG].pair_id.value_counts().index[0]
    for m in C.MODELS:
        q = d[(d.pair_id == pid) & (d.model == m)]
        ax.scatter(q.rot_err, q.P_oracle, s=16, color=COL[m], marker=MK[m], label=MODEL_NAME[m], alpha=0.75)
    ax.axvline(C.FAIL_ROT_DEG, color=MUTED, ls=":", lw=1)
    ax.set_xlabel("rotation error of the PnP pose (°)")
    ax.set_ylabel("oracle P")
    ax.set_title(f"{pid}: wrong poses still warp the plane well", color=INK, fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "F11_planar_failures")


if __name__ == "__main__":
    main()
