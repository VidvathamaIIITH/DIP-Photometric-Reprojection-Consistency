"""Correctness checks of the hand-written classical operations against reference libraries.
Run: python -m tests.test_classical_ops  (writes results/validation_ops.json)."""
import json, os
import numpy as np
import cv2
import torch
from skimage.metrics import structural_similarity
from prc import config as C
from prc.imaging import ssim_map_np, ssim_map_t, bilinear_np, bilinear_t


def test_images():
    rng = np.random.default_rng(0)
    a = rng.random((96, 128, 3))
    b = np.clip(a + rng.normal(0, 0.1, a.shape), 0, 1)
    yield "random", a, b
    x = np.linspace(0, 1, 160)
    g = np.outer(np.sin(8 * x) * 0.5 + 0.5, np.cos(5 * x[:120]) * 0.5 + 0.5)
    img = np.stack([g, g ** 2, 1 - g], -1)
    yield "smooth", img, np.clip(img * 0.8 + 0.05, 0, 1)


def main():
    out = {}
    worst = 0.0
    for name, a, b in test_images():
        for win in (3, 7):
            for color in (False, True):
                A, B = (a, b) if color else (a[..., 0], b[..., 0])
                ref_mean, ref_map = structural_similarity(A, B, win_size=win, data_range=1.0, full=True,
                                                          channel_axis=2 if color else None)
                mine = ssim_map_np(A, B, win=win)
                pad = (win - 1) // 2
                crop = (slice(pad, -pad), slice(pad, -pad))
                mine_mean = mine[crop].mean() if not color else np.mean([mine[..., c][crop].mean() for c in range(3)])
                d_map = float(np.abs(mine - ref_map).max())
                d_mean = float(abs(mine_mean - ref_mean))
                tA = torch.tensor(A if color else A[..., None]).permute(2, 0, 1)[None]
                tB = torch.tensor(B if color else B[..., None]).permute(2, 0, 1)[None]
                tm = ssim_map_t(tA.double(), tB.double(), win=win)[0].permute(1, 2, 0).numpy()
                d_torch = float(np.abs(tm.squeeze() - mine).max())
                out[f"ssim_{name}_win{win}_{'rgb' if color else 'gray'}"] = dict(max_abs_map_vs_skimage=d_map,
                                                                                    abs_mean_vs_skimage=d_mean,
                                                                                    max_abs_torch_vs_numpy=d_torch)
                worst = max(worst, d_map, d_mean, d_torch)
    assert worst < 1e-10, worst
    # bilinear sampling vs cv2.remap (INTER_LINEAR) on interior sub-pixel locations
    rng = np.random.default_rng(1)
    img = rng.random((60, 80, 3)).astype(np.float32)
    x = rng.uniform(0, 79, (40, 50)).astype(np.float32)
    y = rng.uniform(0, 59, (40, 50)).astype(np.float32)
    ref = cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mine, valid = bilinear_np(img.astype(np.float64), x.astype(np.float64), y.astype(np.float64))
    mt, vt = bilinear_t(torch.tensor(img).permute(2, 0, 1).double(), torch.tensor(x).double(), torch.tensor(y).double())
    from scipy.ndimage import map_coordinates
    exact_ref = np.stack([map_coordinates(img[..., c].astype(np.float64), [y.astype(np.float64), x.astype(np.float64)],
                                          order=1) for c in range(3)], -1)
    d_np = float(np.abs(mine - ref).max())
    d_exact = float(np.abs(mine - exact_ref).max())
    d_t = float(np.abs(mt.permute(1, 2, 0).numpy() - mine).max())
    out["bilinear"] = dict(max_abs_numpy_vs_scipy_exact=d_exact, max_abs_numpy_vs_cv2_remap=d_np,
                           max_abs_torch_vs_numpy=d_t, all_valid=bool(valid.all() and vt.all()))
    # scipy order-1 interpolation is exact bilinear; cv2.remap quantises weights to 1/32 (INTER_BITS = 5), so it can
    # differ by up to 1/32 of the difference between neighbouring values (< 1/32 for values in [0, 1])
    assert d_exact < 1e-12 and d_t < 1e-12 and d_np < 1 / 32, (d_exact, d_t, d_np)
    # integer locations must return the pixel exactly
    xi, yi = np.meshgrid(np.arange(80.0), np.arange(60.0))
    exact, _ = bilinear_np(img.astype(np.float64), xi, yi)
    out["bilinear"]["max_abs_at_integer_coords"] = float(np.abs(exact - img).max())
    assert out["bilinear"]["max_abs_at_integer_coords"] == 0.0
    # AUROC (rank based) vs scipy's Mann-Whitney U; pose AUC on cases with known answers
    from scipy.stats import mannwhitneyu
    from prc.stats import auroc
    from prc.geometry import pose_auc
    rng = np.random.default_rng(2)
    d_auc = 0.0
    for _ in range(20):
        s = rng.normal(size=300).round(1); lab = rng.random(300) < 0.3; s[lab] += 0.5
        U = mannwhitneyu(s[lab], s[~lab]).statistic
        d_auc = max(d_auc, abs(auroc(s, lab) - U / (lab.sum() * (~lab).sum())))
    pa = pose_auc(np.linspace(0, 20, 20001))
    out["auroc_vs_mannwhitney_max_abs"] = float(d_auc)
    out["pose_auc_checks"] = dict(zeros=pose_auc(np.zeros(5)), large=pose_auc(np.full(5, 90.0)), uniform_0_20_at20=pa[20])
    assert d_auc < 1e-12 and pose_auc(np.zeros(5))[5] == 1.0 and pose_auc(np.full(5, 90.0))[20] == 0.0
    assert abs(pa[20] - 0.5) < 1e-3
    os.makedirs(C.RESULTS, exist_ok=True)
    json.dump(out, open(f"{C.RESULTS}/validation_ops.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("ALL CLASSICAL-OP CHECKS PASSED")


if __name__ == "__main__":
    main()
