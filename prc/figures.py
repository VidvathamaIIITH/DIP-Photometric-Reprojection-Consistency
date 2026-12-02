"""Figures (PNG + PDF) from results/ tables and raw CSVs. Every plotted number comes from a file of this run."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C
from . import tum, manifest
from .analysis import load, degrade_frame, selection_frame, A10, MODEL_NAME, DEG_NAME, TAB
from .degrade import degrade, rng_for
from .enhance import enhance
from .spectral import radial_spectrum, R0

COL = {"dust3r": "#eb6834", "mast3r": "#1baf7a", "vggt": "#2a78d6"}       # validated categorical slots 2, 3, 1
MK = {"dust3r": "s", "mast3r": "^", "vggt": "o"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2, "legend.frameon": False,
                     "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white"})


def save(fig, name):
    os.makedirs(C.FIGURES, exist_ok=True)
    if not getattr(fig, "_legend_top", False):      # legend_top() already laid the figure out around its legend
        fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{C.FIGURES}/{name}.{ext}", dpi=200)
    plt.close(fig)
    print("figure", name)


def legend_top(fig, ax, ncol=3):
    h, l = ax.get_legend_handles_labels()
    rows = int(np.ceil(len(l) / ncol))
    top = 1 - (0.12 + 0.28 * rows) / fig.get_figheight()      # reserve ~0.28 in per legend row
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, fontsize=10)
    fig._legend_top = True


# ------------------------------------------------------------- degradation ladder (images)
def fig_ladder():
    p = [q for q in manifest.load() if q["degrade_set"]][0]
    f1 = manifest.frame_of(p, 1)
    im, d = tum.load_frame(p["seq"], f1)
    filled = tum.fill_depth(d)
    fig, axes = plt.subplots(5, 5, figsize=(13, 8.4))
    for r, k in enumerate(C.DEGRADATIONS):
        for c, lv in enumerate([0] + C.LEVELS):
            if lv == 0:
                out = im
            else:
                out, _ = degrade(im, k, lv, rng_for(p["pair_id"], k, lv, 0, 0), depth_filled=filled, exp_dir="over")
            ax = axes[r, c]
            ax.imshow(out); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title("clean" if lv == 0 else f"level {lv}", color=INK)
            if c == 0:
                ax.set_ylabel(DEG_NAME[k], color=INK, fontsize=12)
    fig.suptitle(f"Degradation ladders on {p['short']} frame {p['i']} (exposure shown over-exposed)", color=INK)
    save(fig, "F1_degradation_ladder")


def fig_enhance_examples():
    p = [q for q in manifest.load() if q["degrade_set"]][0]
    im, d = tum.load_frame(p["seq"], manifest.frame_of(p, 1))
    filled = tum.fill_depth(d)
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.2))
    for c, k in enumerate(C.ENHANCE_FOR):
        deg, _ = degrade(im, k, 3, rng_for(p["pair_id"], k, 3, 0, 0), depth_filled=filled, exp_dir="over")
        enh, _ = enhance(deg, k)
        for r, (img, lab) in enumerate([(deg, f"{DEG_NAME[k]} L3"), (enh, f"+ {C.ENHANCE_FOR[k]}")]):
            ax = axes[r, c]; ax.imshow(img); ax.set_title(lab, color=INK); ax.axis("off")
    save(fig, "F1b_enhancement_examples")


# ------------------------------------------------------------- harness validation
def fig_harness():
    v = json.load(open(f"{C.RESULTS}/validation_harness.json"))
    d = pd.read_csv(f"{C.RESULTS}/validation_harness.csv")
    per = d.groupby(["pair_id", "angle"])["P"].mean().unstack()
    cov = d.groupby(["pair_id", "angle"])["cov"].mean().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for pid in per.index:
        ax[0].plot(v["angles"], per.loc[pid].to_numpy(), color=GRID, lw=0.8, zorder=1)
    ax[0].plot(v["angles"], v["mean_P_by_angle"], color=INK, marker="o", label="mean of 100 pairs", zorder=3)
    ax[0].set_xlabel("rotation perturbation of GT pose (deg)"); ax[0].set_ylabel("P (GT depth + perturbed pose)")
    ax[0].set_xticks(v["angles"]); ax[0].legend()
    ax[1].plot(v["angles"], v["mean_cov_by_angle"], color=INK, marker="o")
    ax[1].set_xlabel("rotation perturbation (deg)"); ax[1].set_ylabel("coverage |Ω|/HW"); ax[1].set_xticks(v["angles"])
    fig.suptitle(f"Harness validation: GT is the minimum for {v['frac_pairs_gt_is_minimum']:.0%} of pairs, "
                 f"P strictly increasing for {v['frac_pairs_strictly_monotonic']:.0%}", color=INK, fontsize=11)
    save(fig, "F2_harness_validation")


# ------------------------------------------------------------- clean baseline
def fig_clean():
    t = pd.read_csv(f"{TAB}/T1_clean_baseline.csv")
    t = t[t.baseline != "all"]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(3)
    for i, m in enumerate(C.MODELS):
        r = t[t.model == m].set_index("baseline").loc[list(C.BASELINES)]
        ax[0].bar(x + (i - 1) * 0.26, r.AUC10, 0.24, color=COL[m], label=MODEL_NAME[m])
        ax[0].errorbar(x + (i - 1) * 0.26, r.AUC10, yerr=[r.AUC10 - r.AUC10_lo, r.AUC10_hi - r.AUC10], fmt="none", ecolor=INK, capsize=3, lw=1)
        ax[1].bar(x + (i - 1) * 0.26, r.absrel, 0.24, color=COL[m])
        ax[2].bar(x + (i - 1) * 0.26, r.P, 0.24, color=COL[m])
    for a, yl in zip(ax, ["pose AUC@10 (PnP, fitted focal)", "view-1 depth AbsRel", "P (clean)"]):
        a.set_xticks(x); a.set_xticklabels(list(C.BASELINES)); a.set_ylabel(yl); a.grid(axis="x", visible=False)
    legend_top(fig, ax[0])
    save(fig, "F3_clean_baseline")


# ------------------------------------------------------------- severity curves
def _sev(metric, ylabel, name, ylim=None, norm=False):
    t = pd.read_csv(f"{TAB}/T2_degradation.csv")
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9), sharey=not norm)
    for ax, k in zip(axes, C.DEGRADATIONS):
        for m in C.MODELS:
            for s, ls in [("both", "-"), ("one", "--")]:
                r = t[(t.model == m) & (t.deg == k) & (t.sym == s)].sort_values("level")
                y = r[metric].to_numpy()
                if norm:
                    y = y / y[0]
                ax.plot(r.level, y, ls, color=COL[m], marker=MK[m], ms=5,
                        label=f"{MODEL_NAME[m]} ({'both views' if s == 'both' else 'one view'})")
                if metric == "AUC10" and s == "both":
                    ax.fill_between(r.level, r.AUC10_lo, r.AUC10_hi, color=COL[m], alpha=0.12, lw=0)
        ax.set_title(DEG_NAME[k], color=INK); ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["clean", "1", "2", "3", "4"])
        ax.set_xlabel("severity")
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].set_ylabel(ylabel)
    legend_top(fig, axes[0], ncol=6)
    save(fig, name)


def fig_severity():
    _sev("AUC10", "pose AUC@10", "F4_pose_auc_vs_severity", ylim=(0, 0.8))
    _sev("rotAUC10", "rotation-only AUC@10", "F4b_rot_auc_vs_severity", ylim=(0, 1.0))
    _sev("absrel", "view-1 depth AbsRel", "F5_depth_absrel_vs_severity")
    _sev("P_oracle", "oracle P / clean", "F6a_oracle_P_vs_severity", norm=True)
    _sev("P_deploy", "deployable P / clean", "F6b_deploy_P_vs_severity", norm=True)
    _sev("conf", "mean confidence / clean", "F6c_confidence_vs_severity", norm=True)
    _sev("cov", "coverage / clean", "F6d_coverage_vs_severity", norm=True)


# ------------------------------------------------------------- failure detection
def fig_detection():
    t = pd.read_csv(f"{TAB}/T3_failure_detection.csv")
    sig = [("P_deploy", "deployable P"), ("P_oracle", "oracle P"), ("conf_mean", "confidence"), ("cov_deploy", "coverage")]
    rows = [("AUROC", f"rotation error > {C.FAIL_ROT_DEG:g}°", "n_fail"),
            ("AUROC2", f"max(rot, trans) > {C.FAIL_MAX_DEG:g}°", "n_fail2")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharey=True)
    for ri, (pre, lab_fail, ncol) in enumerate(rows):
        for ax, m in zip(axes[ri], C.MODELS):
            r = t[t.model == m].set_index("deg").loc[["all"] + C.DEGRADATIONS]
            x = np.arange(len(r))
            for i, (s, lab) in enumerate(sig):
                col = ["#2a78d6", "#9ec5f4", "#eb6834", "#c98500"][i]
                v = r[f"{pre}_{s}"]
                ax.bar(x + (i - 1.5) * 0.2, v, 0.19, color=col, label=lab)
                ax.errorbar(x + (i - 1.5) * 0.2, v, yerr=[v - r[f"{pre}_{s}_lo"], r[f"{pre}_{s}_hi"] - v],
                            fmt="none", ecolor=INK, capsize=2, lw=0.8)
            ax.axhline(0.5, color=MUTED, lw=1, ls=":")
            ax.set_xticks(x)
            ax.set_xticklabels([f"{n}\n({int(c)})" for n, c in zip(["all"] + [DEG_NAME[k] for k in C.DEGRADATIONS], r[ncol])],
                               fontsize=8.5)
            ax.set_title(f"{MODEL_NAME[m]}: failure = {lab_fail}", color=INK, fontsize=10.5)
            ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
        axes[ri, 0].set_ylabel("AUROC (failures in brackets)")
    legend_top(fig, axes[0, 0], ncol=4)
    save(fig, "F7_failure_detection_auroc")


# ------------------------------------------------------------- spectra and explanation
def fig_spectra():
    p = [q for q in manifest.load() if q["degrade_set"]][0]
    im, d = tum.load_frame(p["seq"], manifest.frame_of(p, 1))
    filled = tum.fill_depth(d)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    r, Sc = radial_spectrum(im)
    shades = ["#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]
    for ax, k in zip(axes, C.DEGRADATIONS):
        ax.loglog(r[1:], Sc[1:], color=INK, lw=2, label="clean")
        for lv, sh in zip(C.LEVELS, shades):
            out, _ = degrade(im, k, lv, rng_for(p["pair_id"], k, lv, 0, 0), depth_filled=filled, exp_dir="over")
            _, Sd = radial_spectrum(out)
            ax.loglog(r[1:], Sd[1:], color=sh, lw=1.5, label=f"level {lv}")
        ax.axvline(R0, color=MUTED, ls=":", lw=1)
        ax.set_title(DEG_NAME[k], color=INK); ax.set_xlabel("spatial frequency (cycles/px)")
    axes[0].set_ylabel("radially averaged power S(r)")
    legend_top(fig, axes[0], ncol=5)
    save(fig, "F8_radial_spectra")
    t = pd.read_csv(f"{TAB}/T4_explanation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9), sharey=True)
    for ax, (s, lab) in zip(axes, [("rho", "retained HF energy ρ"), ("contrast", "retained contrast"), ("clip", "clipped fraction")]):
        for i, m in enumerate(C.MODELS):
            rr = t[t.model == m].set_index("deg").loc[["all"] + C.DEGRADATIONS]
            ax.bar(np.arange(6) + (i - 1) * 0.26, rr[f"r_{s}"], 0.24, color=COL[m], label=MODEL_NAME[m])
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(np.arange(6)); ax.set_xticklabels(["pooled"] + [DEG_NAME[k] for k in C.DEGRADATIONS], rotation=30, ha="right")
        ax.set_title(f"Spearman(pose error, {lab})", color=INK, fontsize=11); ax.grid(axis="x", visible=False)
    legend_top(fig, axes[0])
    save(fig, "F9_explanation_spearman")


# ------------------------------------------------------------- enhancement / selection
def fig_selection():
    t = pd.read_csv(f"{TAB}/T5_enhancement_selection.csv")
    strat = [("never", "never enhance", "#b4b2a9"), ("always", "always enhance", "#c98500"),
             ("P", "P-guided", "#2a78d6"), ("oracle", "GT oracle", "#1f1f1e")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, m in zip(axes, C.MODELS):
        r = t[t.model == m].set_index("deg").loc[["all"] + list(C.ENHANCE_FOR)]
        x = np.arange(len(r))
        for i, (s, lab, col) in enumerate(strat):
            ax.bar(x + (i - 1.5) * 0.2, r[f"AUC10_{s}"], 0.19, color=col, label=lab)
            ax.errorbar(x + (i - 1.5) * 0.2, r[f"AUC10_{s}"], yerr=[r[f"AUC10_{s}"] - r[f"AUC10_{s}_lo"], r[f"AUC10_{s}_hi"] - r[f"AUC10_{s}"]],
                        fmt="none", ecolor=INK, capsize=2, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(["all"] + [DEG_NAME[k] for k in C.ENHANCE_FOR], rotation=30, ha="right")
        ax.set_title(MODEL_NAME[m], color=INK); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("pose AUC@10")
    legend_top(fig, axes[0], ncol=4)
    save(fig, "F10_enhancement_selection")
    t = pd.read_csv(f"{TAB}/T5b_selection_by_level.csv")
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharey=True, sharex=True)
    for i, m in enumerate(C.MODELS):
        for j, k in enumerate(C.ENHANCE_FOR):
            ax = axes[i, j]
            r = t[(t.model == m) & (t.deg == k)].sort_values("level")
            for s, lab, col in strat:
                ax.plot(r.level, r[f"AUC10_{s}"], "-o", ms=4, color=col, label=lab)
            if i == 0:
                ax.set_title(DEG_NAME[k], color=INK)
            if j == 0:
                ax.set_ylabel(f"{MODEL_NAME[m]}\npose AUC@10")
            if i == 2:
                ax.set_xlabel("severity"); ax.set_xticks(C.LEVELS)
    legend_top(fig, axes[0, 0], ncol=4)
    save(fig, "F10b_selection_by_level")


def main(which="all"):
    fig_ladder(); fig_enhance_examples(); fig_harness()
    if os.path.exists(f"{TAB}/T1_clean_baseline.csv"):
        fig_clean()
    if os.path.exists(f"{TAB}/T2_degradation.csv"):
        fig_severity(); fig_detection(); fig_spectra()
    if os.path.exists(f"{TAB}/T5_enhancement_selection.csv"):
        fig_selection()


if __name__ == "__main__":
    main()
