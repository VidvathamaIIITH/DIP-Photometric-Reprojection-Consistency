"""Per-model confidence threshold, fixed before any degraded run: the CONF_QUANTILE quantile of each model's confidence
over all pixels (both views) of the 100 clean manifest pairs. Writes results/conf_thresholds.json.
Needed because the three models' confidence scales differ in practice (e.g. VGGT's point confidence is near 1 on
low-texture scenes), so a single absolute threshold would keep almost no VGGT pixels there."""
import json, os
import numpy as np
from . import config as C
from . import manifest
from .runner import PairData

PATH = f"{C.RESULTS}/conf_thresholds.json"


def load_thresholds():
    return json.load(open(PATH))["thresholds"]


def main():
    from .models import load_model
    pairs = manifest.load()
    out = {}
    rng = np.random.default_rng(0)
    for name in C.MODELS:
        m = load_model(name)
        samples = []
        for p in pairs:
            D = PairData.get(p)
            o = m(D["im"][0], D["im"][1], D["K"])
            c = np.concatenate([o["C1"].ravel(), o["C2"].ravel()])
            samples.append(rng.choice(c[np.isfinite(c)], 20000, replace=False))
        s = np.concatenate(samples)
        out[name] = dict(threshold=float(np.quantile(s, C.CONF_QUANTILE)),
                         quantiles={q: float(np.quantile(s, q)) for q in (0.05, 0.1, 0.2, 0.5, 0.8, 0.95)})
        del m
        import torch; torch.cuda.empty_cache()
        print(name, out[name], flush=True)
    os.makedirs(C.RESULTS, exist_ok=True)
    json.dump(dict(quantile=C.CONF_QUANTILE, thresholds={k: v["threshold"] for k, v in out.items()}, detail=out),
              open(PATH, "w"), indent=1)


if __name__ == "__main__":
    main()
