"""No-reference degradation assessment (the "Assess" stage of the navigation front-end).
From one degraded image only, hand-crafted DIP features (intensity statistics and clipping, Haar noise estimate,
Laplacian/gradient energy, radial spectrum slope and high/low-frequency ratio, spectral anisotropy, cepstral
motion-blur peak, dark channel, saturation, colourfulness, local contrast) feed a small random forest (written here
in NumPy; histogram-binned CART trees with Gini splits) that predicts the degradation type and severity jointly
(21 classes: clean + 5 types x 4 levels). Evaluation is pair-disjoint (2-fold, sequence-stratified) and, as a harder
check, leave-one-sequence-out. Run: python -m prc.nriqa"""
import json, os, pickle, time
from functools import lru_cache
import numpy as np
import cv2
from . import config as C
from .enhance import noise_sigma, dark_channel
from .psf_estimate import estimate_psf, angle_error

OUT = f"{C.RESULTS}/nriqa"
TYPES = list(C.DEGRADATIONS)                      # exposure, noise, motion_blur, low_light, haze
N_CLS = 1 + 4 * len(TYPES)
FEATURES = ["mean", "median", "std", "p01", "p99", "clip_lo", "clip_hi", "dark_frac", "bright_frac", "noise_sigma",
            "noise_rel", "lap_var", "grad_mean", "spec_slope", "hf_lf", "spec_aniso", "cep_strength", "cep_len",
            "dark_channel", "saturation", "colourfulness", "local_contrast", "lc_rel"]


def label_of(deg, level):
    return 0 if deg == "clean" or level == 0 else 1 + TYPES.index(deg) * 4 + (level - 1)


def decode(cls):
    return ("clean", 0) if cls == 0 else (TYPES[(cls - 1) // 4], (cls - 1) % 4 + 1)


# ------------------------------------------------------------------------------------------ features
def _spectrum(g):
    H, W = g.shape
    F = np.fft.fftshift(np.fft.fft2((g - g.mean()) * np.outer(np.hanning(H), np.hanning(W))))
    P = np.abs(F) ** 2 / (H * W)
    fy, fx = np.mgrid[-(H // 2):H - H // 2, -(W // 2):W - W // 2]
    fy, fx = fy / H, fx / W
    return P, np.hypot(fx, fy), np.arctan2(fy, fx)


def features(img_u8):
    g8 = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    g = g8.astype(np.float64) / 255.0
    f = {}
    f["mean"], f["median"], f["std"] = g.mean(), np.median(g), g.std()
    f["p01"], f["p99"] = np.percentile(g, [1, 99])
    f["clip_lo"] = float((img_u8 == 0).any(-1).mean())
    f["clip_hi"] = float((img_u8 == 255).any(-1).mean())
    f["dark_frac"], f["bright_frac"] = float((g < 0.08).mean()), float((g > 0.92).mean())
    ns = noise_sigma(img_u8) / 255.0
    f["noise_sigma"], f["noise_rel"] = ns, ns / (g.std() + 1e-6)
    f["lap_var"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
    gx, gy = cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1)
    f["grad_mean"] = float(np.hypot(gx, gy).mean())
    small = cv2.resize(g, (320, 240), interpolation=cv2.INTER_AREA)
    P, r, th = _spectrum(small)
    band = (r > 0.02) & (r < 0.45)
    lr, lp = np.log(r[band]), np.log(P[band] + 1e-20)
    f["spec_slope"] = float(np.polyfit(lr, lp, 1)[0])
    f["hf_lf"] = float(np.log((P[r > 0.25].mean() + 1e-20) / (P[(r > 0.02) & (r < 0.1)].mean() + 1e-20)))
    mid = (r > 0.08) & (r < 0.3)
    ang = (th[mid] % np.pi)
    e = np.bincount(np.minimum((ang / np.pi * 8).astype(int), 7), np.log(P[mid] + 1e-20), 8) / \
        np.maximum(np.bincount(np.minimum((ang / np.pi * 8).astype(int), 7), None, 8), 1)
    f["spec_aniso"] = float(e.max() - e.min())
    ps = estimate_psf(img_u8)
    f["cep_strength"], f["cep_len"] = ps["strength"], ps["length"]
    s3 = cv2.resize(img_u8, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    f["dark_channel"] = float(dark_channel(s3, 7).mean())
    f["saturation"] = float(cv2.cvtColor(s3, cv2.COLOR_RGB2HSV)[..., 1].mean())
    R, G, B = s3[..., 0], s3[..., 1], s3[..., 2]
    rg, yb = R - G, 0.5 * (R + G) - B
    f["colourfulness"] = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))
    sg = small.astype(np.float32)
    mu = cv2.blur(sg, (7, 7)); var = cv2.blur(sg * sg, (7, 7)) - mu * mu
    f["local_contrast"] = float(np.sqrt(np.clip(var, 0, None)).mean())
    f["lc_rel"] = f["local_contrast"] / (g.std() + 1e-6)
    return {k: float(f[k]) for k in FEATURES}, ps


# ------------------------------------------------------------------------------------------ random forest
class Forest:
    """Random forest of CART trees on quantile-binned features (Gini impurity, bootstrap, sqrt(F) features/split)."""

    def __init__(self, n_trees=80, max_depth=14, min_leaf=3, n_bins=32, seed=0):
        self.n_trees, self.max_depth, self.min_leaf, self.n_bins, self.seed = n_trees, max_depth, min_leaf, n_bins, seed

    def _bin(self, X):
        return np.stack([np.searchsorted(self.edges[j], X[:, j], side="right") for j in range(X.shape[1])], 1).astype(np.int64)

    def fit(self, X, y, w=None):
        n, F = X.shape
        self.K = N_CLS
        w = np.ones(n) if w is None else w
        self.edges = [np.unique(np.quantile(X[:, j], np.linspace(0, 1, self.n_bins + 1)[1:-1])) for j in range(F)]
        Xb = self._bin(X)
        rng = np.random.default_rng(self.seed)
        self.trees, self.importance = [], np.zeros(F)
        mtry = max(1, int(np.sqrt(F)))
        for _ in range(self.n_trees):
            boot = rng.integers(0, n, n)
            nodes = []                                     # (feature, bin_threshold, left, right, value)
            def grow(idx, depth):
                cnt = np.bincount(y[idx], w[idx], self.K)
                tot = cnt.sum()
                me = len(nodes); nodes.append([-1, 0, -1, -1, cnt / max(tot, 1e-12)])
                if depth >= self.max_depth or len(idx) < 2 * self.min_leaf or (cnt > 0).sum() <= 1:
                    return me
                gini0 = 1 - ((cnt / tot) ** 2).sum()
                best = (0.0, None, None)
                for j in rng.choice(F, mtry, replace=False):
                    nb = len(self.edges[j]) + 1
                    h = np.bincount(Xb[idx, j] * self.K + y[idx], w[idx], nb * self.K).reshape(nb, self.K)
                    L = np.cumsum(h, 0)[:-1]; R = tot_vec = cnt[None, :] - L
                    nl, nr = L.sum(1), R.sum(1)
                    ok = (nl > 0) & (nr > 0)
                    if not ok.any():
                        continue
                    gl = 1 - ((L / np.maximum(nl, 1e-12)[:, None]) ** 2).sum(1)
                    gr = 1 - ((R / np.maximum(nr, 1e-12)[:, None]) ** 2).sum(1)
                    gain = gini0 - (nl * gl + nr * gr) / tot
                    gain[~ok] = -1
                    b = int(np.argmax(gain))
                    if gain[b] > best[0]:
                        best = (gain[b], j, b)
                if best[1] is None:
                    return me
                gain, j, b = best
                self.importance[j] += gain * tot
                left = idx[Xb[idx, j] <= b]; right = idx[Xb[idx, j] > b]
                if len(left) < self.min_leaf or len(right) < self.min_leaf:
                    return me
                nodes[me][0], nodes[me][1] = j, b
                nodes[me][2] = grow(left, depth + 1)
                nodes[me][3] = grow(right, depth + 1)
                return me
            grow(boot, 0)
            self.trees.append((np.array([nd[0] for nd in nodes]), np.array([nd[1] for nd in nodes]),
                               np.array([nd[2] for nd in nodes]), np.array([nd[3] for nd in nodes]),
                               np.stack([nd[4] for nd in nodes])))
        self.importance /= self.importance.sum()
        return self

    def predict_proba(self, X):
        Xb = self._bin(X)
        out = np.zeros((len(X), self.K))
        ar = np.arange(len(X))
        for fe, th, le, ri, val in self.trees:
            node = np.zeros(len(X), np.int64)
            for _ in range(self.max_depth + 1):
                f = fe[node]
                inner = f >= 0
                if not inner.any():
                    break
                go_left = Xb[ar, np.maximum(f, 0)] <= th[node]
                node = np.where(inner, np.where(go_left, le[node], ri[node]), node)
            out += val[node]
        return out / len(self.trees)


def decide(proba):
    """Type = argmax of the summed probability of each type (clean is its own type); level = argmax within that type."""
    tp = np.concatenate([proba[:, :1], proba[:, 1:].reshape(len(proba), len(TYPES), 4).sum(2)], 1)
    t = tp.argmax(1)
    lv = np.where(t == 0, 0, proba[:, 1:].reshape(len(proba), len(TYPES), 4)[np.arange(len(proba)), np.maximum(t - 1, 0)].argmax(1) + 1)
    names = np.array(["clean"] + TYPES)[t]
    return names, lv


# ------------------------------------------------------------------------------------------ dataset
def _pair_rows(p):
    from .runner import PairData
    from .degrade import degrade, rng_for, exposure_direction
    D = PairData.get(p)
    rows = []
    for v in (0, 1):
        f, ps = features(D["im"][v])
        rows.append(dict(pair_id=p["pair_id"], seq=p["seq"], deg="clean", level=0, seed=-1, view=v + 1, **f,
                         psf_len=ps["length"], psf_angle=ps["angle"], true_len=np.nan, true_angle=np.nan))
    for k in TYPES:
        for lv in C.LEVELS:
            for sd in C.SEEDS:
                ed = exposure_direction(p["pair_id"], sd) if k == "exposure" else "-"
                for v in (0, 1):
                    img, meta = degrade(D["im"][v], k, lv, rng_for(p["pair_id"], k, lv, v, sd),
                                        depth_filled=D["filled"][v], exp_dir=ed if ed != "-" else "over")
                    f, ps = features(img)
                    rows.append(dict(pair_id=p["pair_id"], seq=p["seq"], deg=k, level=lv, seed=sd, view=v + 1, **f,
                                     psf_len=ps["length"], psf_angle=ps["angle"],
                                     true_len=meta.get("length", np.nan), true_angle=meta.get("angle", np.nan)))
    return rows


def build_dataset():
    import pandas as pd
    from multiprocessing import Pool
    from . import manifest
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/features.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    pairs = [p for p in manifest.load() if p["degrade_set"]]
    t = time.time()
    with Pool(6) as pool:
        res = pool.map(_pair_rows, pairs, chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(path, index=False)
    print(f"features for {len(df)} images in {time.time() - t:.0f}s")
    return df


def folds(df):
    """Two pair-disjoint, sequence-stratified folds: within each sequence, sorted pairs alternate between folds."""
    fold = {}
    for s, g in df.groupby("seq"):
        for i, pid in enumerate(sorted(g.pair_id.unique())):
            fold[pid] = i % 2
    return df.pair_id.map(fold).to_numpy()


def _weights(y):
    c = np.bincount(y, minlength=N_CLS).astype(float)
    return (c.max() / np.maximum(c, 1))[y]


def evaluate(df, split):
    """Out-of-fold predictions for the given split vector (fold ids); returns proba array."""
    X = df[FEATURES].to_numpy(np.float64)
    y = np.array([label_of(d, l) for d, l in zip(df.deg, df.level)])
    proba = np.zeros((len(df), N_CLS))
    imps = []
    for k in np.unique(split):
        tr, te = split != k, split == k
        m = Forest(seed=int(k) if np.issubdtype(type(k), np.integer) else 0).fit(X[tr], y[tr], _weights(y[tr]))
        proba[te] = m.predict_proba(X[te])
        imps.append(m.importance)
    return proba, np.mean(imps, 0)


def metrics(df, proba):
    names, lv = decide(proba)
    d = df.assign(pred_deg=names, pred_level=lv)
    out = dict(type_acc=float((d.pred_deg == d.deg).mean()))
    per = {}
    for k in ["clean"] + TYPES:
        x = d[d.deg == k]
        per[k] = dict(n=int(len(x)), type_acc=float((x.pred_deg == k).mean()),
                      level_acc=float((x.pred_level == x.level).mean()),
                      level_within1=float((np.abs(x.pred_level - x.level) <= 1).mean()),
                      level_acc_given_type=float((x[x.pred_deg == k].pred_level == x[x.pred_deg == k].level).mean())
                      if (x.pred_deg == k).any() else float("nan"))
    out["per_type"] = per
    dd = d[d.deg != "clean"]
    out["level_acc"] = float((dd.pred_level == dd.level).mean())
    out["level_within1"] = float((np.abs(dd.pred_level - dd.level) <= 1).mean())
    labels = ["clean"] + TYPES
    cm = np.zeros((len(labels), len(labels)), int)
    for a, b in zip(d.deg, d.pred_deg):
        cm[labels.index(a), labels.index(b)] += 1
    out["confusion"] = cm.tolist(); out["labels"] = labels
    return out, d


def main():
    import pandas as pd
    df = build_dataset()
    df = df.reset_index(drop=True)
    # ---- PSF validation (motion blur, seed 0, both views)
    b = df[(df.deg == "motion_blur") & (df.seed == 0)].copy()
    b["angle_err"] = [angle_error(a, t) for a, t in zip(b.psf_angle, b.true_angle)]
    b["len_err"] = b.psf_len - b.true_len
    psf = b.groupby("level").agg(n=("angle_err", "size"), true_len=("true_len", "first"),
                                 angle_err_med=("angle_err", "median"), angle_err_p90=("angle_err", lambda x: np.percentile(x, 90)),
                                 len_err_med=("len_err", "median"), len_abs_err_med=("len_err", lambda x: np.median(np.abs(x))),
                                 len_abs_err_p90=("len_err", lambda x: np.percentile(np.abs(x), 90)),
                                 frac_angle_within_5=("angle_err", lambda x: float((x <= 5).mean())),
                                 frac_len_within_2=("len_err", lambda x: float((np.abs(x) <= 2).mean()))).reset_index()
    os.makedirs(f"{C.RESULTS}/tables", exist_ok=True)
    psf.to_csv(f"{C.RESULTS}/tables/T8_psf_estimation.csv", index=False)
    print(psf.round(3).to_string())
    # ---- classification: 2-fold pair-disjoint (primary) and leave-one-sequence-out
    split2 = folds(df)
    proba2, imp2 = evaluate(df, split2)
    m2, d2 = metrics(df, proba2)
    seqs = sorted(df.seq.unique())
    split_lo = df.seq.map({s: i for i, s in enumerate(seqs)}).to_numpy()
    proba_lo, _ = evaluate(df, split_lo)
    mlo, _ = metrics(df, proba_lo)
    per_fold = []
    for k in (0, 1):
        mk, _ = metrics(df[split2 == k].reset_index(drop=True), proba2[split2 == k])
        per_fold.append(dict(test_fold=k, type_acc=mk["type_acc"], level_acc=mk["level_acc"], level_within1=mk["level_within1"]))
    res = dict(two_fold=m2, two_fold_per_fold=per_fold, leave_one_sequence_out=mlo,
               feature_importance=dict(zip(FEATURES, map(float, imp2))), n_images=int(len(df)),
               psf=psf.to_dict(orient="records"))
    json.dump(res, open(f"{OUT}/metrics.json", "w"), indent=1)
    rows = []
    for k, v in m2["per_type"].items():
        rows.append(dict(type=k, **v, loso_type_acc=mlo["per_type"][k]["type_acc"], loso_level_within1=mlo["per_type"][k]["level_within1"]))
    pd.DataFrame(rows).to_csv(f"{C.RESULTS}/tables/T8_nriqa_per_type.csv", index=False)
    pd.DataFrame(m2["confusion"], index=m2["labels"], columns=m2["labels"]).to_csv(f"{C.RESULTS}/tables/T8_nriqa_confusion.csv")
    pd.DataFrame({"feature": FEATURES, "importance": imp2}).sort_values("importance", ascending=False).to_csv(
        f"{C.RESULTS}/tables/T8_nriqa_importance.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k in ("two_fold_per_fold",)}, indent=1))
    print("2-fold type acc", m2["type_acc"], "level acc", m2["level_acc"], "within1", m2["level_within1"],
          "| LOSO type acc", mlo["type_acc"], "within1", mlo["level_within1"])
    # ---- out-of-fold predictions on the GPU evaluation subset (levels 2/4, both views, seed 0, + clean)
    sub = d2[((d2.deg == "clean")) | ((d2.seed == 0) & d2.level.isin([2, 4]))]
    sub[["pair_id", "deg", "level", "view", "pred_deg", "pred_level", "psf_len", "psf_angle"]].to_csv(
        f"{OUT}/predictions_subset.csv", index=False)
    print("subset rows", len(sub))
    # ---- final model on all pairs
    X = df[FEATURES].to_numpy(np.float64)
    y = np.array([label_of(a, b) for a, b in zip(df.deg, df.level)])
    from prc import nriqa as _mod                 # pickle the importable class, not __main__.Forest
    model = _mod.Forest(seed=0).fit(X, y, _weights(y))
    pickle.dump(model, open(f"{OUT}/model.pkl", "wb"))
    figures(m2, imp2, b, mlo)


@lru_cache(maxsize=1)
def _model():
    return pickle.load(open(f"{OUT}/model.pkl", "rb"))


def assess(img_u8):
    """No-reference assessment of one image with the model trained on all 60 pairs."""
    f, ps = features(img_u8)
    proba = _model().predict_proba(np.array([[f[k] for k in FEATURES]]))
    names, lv = decide(proba)
    return dict(pred_deg=str(names[0]), pred_level=int(lv[0]), psf_len=ps["length"], psf_angle=ps["angle"],
                psf_strength=ps["strength"], features=f, proba=proba[0].tolist())


def figures(m2, imp, b, mlo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .figures import save, INK, MUTED
    from .analysis import DEG_NAME
    labs = ["Clean"] + [DEG_NAME[k] for k in TYPES]
    cm = np.array(m2["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    ax = axes[0]
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(labs)):
        for j in range(len(labs)):
            ax.text(j, i, f"{100 * cmn[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=30, ha="right")
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False)
    ax.set_title(f"Degradation type, pair-disjoint 2-fold: {100 * m2['type_acc']:.1f}% "
                 f"(unseen scenes: {100 * mlo['type_acc']:.1f}%)", color=INK, fontsize=10.5)
    ax = axes[1]
    o = np.argsort(imp)[::-1][:14][::-1]
    ax.barh(np.array(FEATURES)[o], imp[o], color="#2a78d6")
    ax.set_xlabel("mean Gini importance"); ax.set_title("Most informative no-reference features", color=INK, fontsize=10.5)
    ax.grid(axis="y", visible=False)
    save(fig, "F12_nriqa_assessment")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    jit = np.random.default_rng(0).normal(0, 0.25, len(b))
    ax.scatter(b.true_len + jit, b.psf_len, s=8, alpha=0.5, color="#2a78d6")
    lim = [0, 42]; ax.plot(lim, lim, color=MUTED, lw=1, ls=":")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("true blur length (px)"); ax.set_ylabel("cepstral estimate (px)")
    ax.set_title("Blind PSF length from the cepstrum", color=INK, fontsize=10.5)
    ax = axes[1]
    for lv, col in zip(C.LEVELS, ["#9ec5f4", "#5a9be6", "#2a78d6", "#0d3f7a"]):
        x = b[b.level == lv].angle_err
        ax.hist(np.clip(x, 0, 20), bins=np.arange(0, 20.5, 0.5), histtype="step", lw=1.8, color=col,
                label=f"L{lv} ({C.BLUR_LEN_640[lv]} px): median {np.median(x):.1f}°")
    ax.set_xlabel("angle error (°, clipped at 20)"); ax.set_ylabel("images")
    ax.set_title("Blind PSF direction error", color=INK, fontsize=10.5); ax.legend(fontsize=9)
    save(fig, "F13_psf_estimation")


if __name__ == "__main__":
    main()
