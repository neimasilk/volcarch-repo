"""E239 post hoc: Parts 3 and 4 again with every site weighted equally instead of every fold (see 04_posthoc_folds.py).
usage: python 05_posthoc_weighted.py subset|block|r72 [n_workers]    out: results/posthoc_weighted_<part>.csv"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e239", HERE / "01_site_uncertainty.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def start():
    m.init()


def one(job):
    part, s = job
    b = m.W["base"]
    f = lambda d: b.assign_blocks(d.x.to_numpy(), d.y.to_numpy())
    if part == "subset":
        P = m.W["all"].sample(n=len(m.W["clean"]), random_state=239_500 + s).reset_index(drop=True)
    elif part == "r72":
        P = m.W["clean"].sample(n=72, random_state=239_900 + s).reset_index(drop=True)
    else:
        P = m.W["clean"][f(m.W["clean"]) != 130183].reset_index(drop=True)
    rng = np.random.default_rng(b.RANDOM_SEED + 1000 * s)
    n = len(P) * b.PSEUDOABSENCE_RATIO
    ev, r0 = b.draw_random(m.W["frame"], n, rng), b.draw_random(m.W["frame"], n, rng)
    hy = m.background("H", P, n, rng)
    g, k = [], []
    for test in np.array_split(np.unique(np.concatenate([f(P), f(ev), f(r0)])), b.N_FOLDS):
        tr, te, e = P[~np.isin(f(P), test)], P[np.isin(f(P), test)], ev[np.isin(f(ev), test)]
        if len(te) and len(e):
            a = [np.mean(list(m.auc(tr, x[~np.isin(f(x), test)], te, e).values())) for x in (hy, r0)]
            g.append(a[0] - a[1])
            k.append(len(te))
    return {"part": part, "seed": s, "n": len(P), "folds": len(k), "smallest_fold": min(k), "equal_folds": np.mean(g), "equal_sites": np.average(g, weights=k)}


if __name__ == "__main__":
    part = sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, initializer=start) as ex:
        d = pd.DataFrame(list(ex.map(one, [(part, s) for s in range({"subset": 60, "block": 10, "r72": 30}[part])])))
    d.to_csv(HERE / f"results/posthoc_weighted_{part}.csv", index=False)
    print(part, len(d), "| smallest fold (median)", d.smallest_fold.median(), "|", {c: (round(d[c].mean(), 4), "sd", round(d[c].std(), 4), "max", round(d[c].max(), 3), "positive", f"{(d[c] > 0).sum()}/{len(d)}", "at or above +0.0132:", int((d[c] >= 0.0132).sum())) for c in ("equal_folds", "equal_sites")})
