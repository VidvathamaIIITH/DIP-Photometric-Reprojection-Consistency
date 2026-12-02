"""Part II illustration figures: the restoration bank on one frame (F18) and the virtual laser scan (F19)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C
from . import manifest
from .runner import PairData
from .frontend import degraded_pair, apply_method, methods_for, virtual_scan, SCAN_BAND, SCAN_PCT
from .restore import LABEL
from .analysis import DEG_NAME
from .figures import save, INK


def fig_bank_examples(pid="fr1_desk_large_00113", level=4):
    p = next(q for q in manifest.load() if q["pair_id"] == pid)
    ncol = max(len(methods_for(k)) for k in C.DEGRADATIONS)
    fig, axes = plt.subplots(len(C.DEGRADATIONS), ncol, figsize=(2.6 * ncol, 2.15 * len(C.DEGRADATIONS)))
    for i, k in enumerate(C.DEGRADATIONS):
        raw, meta, _ = degraded_pair(p, k, level)
        for j in range(ncol):
            ax = axes[i, j]; ax.axis("off")
            ms = methods_for(k)
            if j < len(ms):
                im, _ = apply_method(raw, k, ms[j], meta)
                ax.imshow(im[0])
                ax.set_title(("raw: " + DEG_NAME[k] + f" L{level}") if ms[j] == "none" else LABEL[ms[j]], fontsize=9, color=INK)
    save(fig, "F18_restoration_examples")


def fig_scan(model_name="mast3r", pid="fr1_desk_large_00113", kind="motion_blur", level=4):
    """Virtual laser scan from view-1 depth: GT, clean prediction, degraded, restored."""
    import torch
    from .models import load_model
    from .calibrate import load_thresholds
    from .imaging import model_depth
    p = next(q for q in manifest.load() if q["pair_id"] == pid)
    D = PairData.get(p)
    m = load_model(model_name)
    gt = model_depth(model_name, D["depth"][0])
    H = gt.shape[0]; r0, r1 = int(SCAN_BAND[0] * H), int(SCAN_BAND[1] * H)
    rows = [("clean", "clean", 0, "none"), (f"{DEG_NAME[kind]} L{level}", kind, level, "none"),
            ("Wiener, known PSF", kind, level, "wiener_known")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
    colors = ["#1baf7a", "#eb6834", "#2a78d6"]
    def scan(z):
        valid = (gt > C.DEPTH_RANGE[0]) & (gt < C.DEPTH_RANGE[1])
        s = np.median(gt[valid]) / np.median(z[valid])
        out = []
        for c in range(gt.shape[1]):
            v = valid[r0:r1, c]
            out.append(np.percentile(z[r0:r1, c][v] * s, SCAN_PCT) if v.sum() >= 5 else np.nan)
        return np.asarray(out)
    gscan = []
    for c in range(gt.shape[1]):
        v = (gt[r0:r1, c] > C.DEPTH_RANGE[0]) & (gt[r0:r1, c] < C.DEPTH_RANGE[1])
        gscan.append(np.percentile(gt[r0:r1, c][v], SCAN_PCT) if v.sum() >= 5 else np.nan)
    axes[1].plot(gscan, color="k", lw=2.5, label="ground truth (depth sensor)")
    for (lab, k, lv, meth), col in zip(rows, colors):
        raw, meta, _ = degraded_pair(p, k, lv)
        inp, _ = apply_method(raw, k, meth, meta)
        o = m(inp[0], inp[1], D["K"])
        sc = virtual_scan(o["X11"][..., 2], gt)
        axes[1].plot(scan(o["X11"][..., 2]), color=col, lw=1.6,
                     label=f"{lab}: AbsRel {sc['scan_absrel']:.3f}, unsafe cols {100 * sc['scan_unsafe']:.0f}%")
        if k == "clean":
            axes[0].imshow(o["A1"]); axes[0].axhspan(r0, r1, color="#2a78d6", alpha=0.25)
    axes[0].axis("off"); axes[0].set_title("view 1 and the scan band (rows 40-60%)", color=INK, fontsize=10)
    axes[1].set_xlabel("image column"); axes[1].set_ylabel("range to nearest obstacle (m)")
    axes[1].legend(fontsize=8.5); axes[1].set_title(f"Virtual laser scan from {model_name.upper() if model_name!='mast3r' else 'MASt3R'} depth, {pid}", color=INK, fontsize=10)
    save(fig, "F19_virtual_scan")


if __name__ == "__main__":
    import sys
    if "scan" in sys.argv:
        fig_scan()
    else:
        fig_bank_examples()
