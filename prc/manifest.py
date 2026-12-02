"""Frozen pair manifest: 100 clean pairs (6 sequences x 3 baselines) and the 60-pair degradation subset.
Baselines are frame gaps chosen per sequence from its camera speed (see config.BASELINES). A candidate pair is kept only if the camera moved >= MIN_TRANSLATION and at least
MIN_OVERLAP of view-1 pixels with GT depth are visible, unoccluded, in view 2 (checked with GT depth and poses).
Within a baseline, start frames are at least 10 frames apart (no near-duplicate pairs); since every baseline has a
different gap, pairs of different baselines are always distinct."""
import json, os
import numpy as np
from . import config as C
from . import tum
from .geometry import rel_pose_gt, rot_err_deg


def gt_overlap(seq, f1, f2, K, stride=8):
    """Fraction of view-1 GT-depth pixels (on a stride grid) that project inside view 2 with consistent GT depth."""
    _, d1 = tum.load_frame(seq, f1)
    _, d2 = tum.load_frame(seq, f2)
    # backproject on the strided grid with the matching strided intrinsics
    Ks = K.copy(); Ks[0, 0] /= stride; Ks[1, 1] /= stride
    Ks[0, 2] = (K[0, 2] + 0.5) / stride - 0.5; Ks[1, 2] = (K[1, 2] + 0.5) / stride - 0.5
    X = tum.backproject(d1[::stride, ::stride], Ks).reshape(-1, 3)
    X = X[np.isfinite(X).all(1)]
    if len(X) < 50:
        return 0.0
    R, t = rel_pose_gt(f1["c2w"], f2["c2w"])
    Y = X @ R.T + t
    z = Y[:, 2]
    u = K[0, 0] * Y[:, 0] / np.where(z > 0, z, 1) + K[0, 2]
    v = K[1, 1] * Y[:, 1] / np.where(z > 0, z, 1) + K[1, 2]
    ok = (z > 0) & (u >= 0) & (u <= 639) & (v >= 0) & (v <= 479)
    ui, vi = np.clip(np.round(u).astype(int), 0, 639), np.clip(np.round(v).astype(int), 0, 479)
    dd = d2[vi, ui]
    ok &= (dd > 0) & (np.abs(z - dd) <= C.OCC_TOL * dd)
    return float(ok.mean())


def baseline_gaps(frs):
    """Frame gap of each baseline for one sequence: target displacement / median per-frame camera translation."""
    pos = np.array([f["c2w"][:3, 3] for f in frs])
    idx = np.array([f["idx"] for f in frs])
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1) / np.maximum(np.diff(idx), 1)
    speed = float(np.median(step))
    return {b: max(2, int(round(tgt / speed))) for b, tgt in C.BASELINES.items()}


def cell_counts(n_total, seqs, baselines):
    """Spread n_total over (sequence, baseline) cells as evenly as possible, extra pairs given round-robin so that every
    baseline gets the same number (+-1) and every sequence the same number (+-1)."""
    cells = [(s, b) for s in seqs for b in baselines]
    base = n_total // len(cells)
    counts = {c: base for c in cells}
    extra = n_total - base * len(cells)
    # walk diagonally through the sequence x baseline grid so extras are balanced on both axes
    order = [(seqs[i % len(seqs)], baselines[(i + i // len(seqs)) % len(baselines)]) for i in range(len(cells))]
    for c in order[:extra]:
        counts[c] += 1
    return counts


def build():
    seqs, bls = list(C.SEQUENCES), list(C.BASELINES)
    counts = cell_counts(C.N_CLEAN_PAIRS, seqs, bls)
    pairs = []
    for seq in seqs:
        frs = tum.frames(seq)
        K, _ = tum.camera(seq)
        by_idx = {f["idx"]: f for f in frs}
        gaps = baseline_gaps(frs)
        for b in bls:
            used = []                                     # start frames already used in this baseline
            gap = gaps[b]
            n = counts[(seq, b)]
            starts = [f["idx"] for f in frs if f["idx"] + gap in by_idx]
            # evenly spaced target positions; take the first admissible candidate at or after each target
            targets = np.linspace(0, len(starts) - 1, n + 2)[1:-1]
            chosen = []
            for tg in targets:
                for k in list(range(int(round(tg)), len(starts))) + list(range(int(round(tg)) - 1, -1, -1)):
                    i = starts[k]
                    j = i + gap
                    if any(abs(i - u) < 10 for u in used):  # no near-duplicate pairs within a baseline
                        continue
                    f1, f2 = by_idx[i], by_idx[j]
                    R, t = rel_pose_gt(f1["c2w"], f2["c2w"])
                    if np.linalg.norm(t) < C.MIN_TRANSLATION:
                        continue
                    ov = gt_overlap(seq, f1, f2, K)
                    if ov < C.MIN_OVERLAP:
                        continue
                    chosen.append(dict(seq=seq, short=C.SEQ_SHORT[seq], category=C.SEQUENCES[seq][1], baseline=b, gap=gap,
                                       i=i, j=j, rgb1=f1["rgb"], rgb2=f2["rgb"], t1=f1["t"], t2=f2["t"],
                                       gt_rot_deg=rot_err_deg(np.eye(3), R), gt_trans_m=float(np.linalg.norm(t)),
                                       gt_overlap=ov))
                    used.append(i)
                    break
            if len(chosen) < n:
                raise RuntimeError(f"{seq} {b}: only {len(chosen)} of {n} admissible pairs")
            pairs += chosen
    for p in pairs:
        p["pair_id"] = f"{p['short']}_{p['baseline']}_{p['i']:05d}"
    # degradation subset: in every cell take an evenly spaced subset of the cell's pairs
    dcounts = cell_counts(C.N_DEGRADE_PAIRS, seqs, bls)
    for seq in seqs:
        for b in bls:
            cell = [p for p in pairs if p["seq"] == seq and p["baseline"] == b]
            pick = set(np.round(np.linspace(0, len(cell) - 1, dcounts[(seq, b)])).astype(int).tolist())
            for k, p in enumerate(cell):
                p["degrade_set"] = k in pick
    assert len(pairs) == C.N_CLEAN_PAIRS and sum(p["degrade_set"] for p in pairs) == C.N_DEGRADE_PAIRS
    os.makedirs(os.path.dirname(C.MANIFEST), exist_ok=True)
    json.dump(dict(config=dict(baseline_target_m=C.BASELINES, gaps={s: baseline_gaps(tum.frames(s)) for s in seqs},
                               min_translation=C.MIN_TRANSLATION, min_overlap=C.MIN_OVERLAP,
                               sequences=C.SEQUENCES), pairs=pairs), open(C.MANIFEST, "w"), indent=1)
    return pairs


def load():
    return json.load(open(C.MANIFEST))["pairs"]


def frame_of(pair, which):
    """Look up the frame dict (with GT pose) of view 1 or 2 of a manifest pair."""
    idx = pair["i"] if which == 1 else pair["j"]
    for f in tum.frames(pair["seq"]):
        if f["idx"] == idx:
            return f
    raise KeyError(idx)
