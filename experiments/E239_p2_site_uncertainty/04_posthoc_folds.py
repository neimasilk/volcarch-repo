"""E239 post hoc (not in DESIGN.md): E217b averages five test folds with equal weight, but the folds hold very different numbers of sites
(cleaned set, seed 0: 9, 26, 121, 4, 1). How do the contrasts look per fold and when every site has equal weight?
common = AUC against the uniform background; own = AUC against the design's own background in the same test fold.
usage: python 04_posthoc_folds.py [n_workers]    out: results/posthoc_folds_raw.csv, results/posthoc_folds.json"""
import importlib.util
import json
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
    which, seed = job
    b, P = m.W["base"], m.W[which]
    f = lambda d: b.assign_blocks(d.x.to_numpy(), d.y.to_numpy())
    rng = np.random.default_rng(b.RANDOM_SEED + 1000 * seed)
    n = len(P) * b.PSEUDOABSENCE_RATIO
    ev = b.draw_random(m.W["frame"], n, rng)
    bg = {"R0": m.background("R0", P, n, rng), "Hl": m.background("H", P, n, rng)}
    u = np.unique(np.concatenate([f(P), f(ev), f(bg["R0"])]))
    out = []
    for k, test in enumerate(np.array_split(u, b.N_FOLDS)):
        tr, te, e = P[~np.isin(f(P), test)], P[np.isin(f(P), test)], ev[np.isin(f(ev), test)]
        if len(te) == 0:
            continue
        for d, x in bg.items():
            own = x[np.isin(f(x), test)]
            c = m.auc(tr, x[~np.isin(f(x), test)], te, e)
            o = m.auc(tr, x[~np.isin(f(x), test)], te, own) if len(own) else {}
            out.append({"set": which, "seed": seed, "fold": k, "sites": len(te), "design": d, "common": np.mean(list(c.values())),
                        "own": np.mean(list(o.values())) if o else np.nan})
    return out


if __name__ == "__main__":
    jobs = [(w, s) for w in ("clean", "all") for s in range(10)]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5, initializer=start) as ex:
        d = pd.DataFrame([r for rs in ex.map(one, jobs) for r in rs])
    d.to_csv(HERE / "results/posthoc_folds_raw.csv", index=False)
    res = {}
    for w, g in d.groupby("set"):
        p = g.pivot_table(index=["seed", "fold", "sites"], columns="design", values=["common", "own"]).reset_index()
        t = pd.DataFrame({"seed": p["seed"], "fold": p["fold"], "sites": p["sites"], "gain": p["common"]["Hl"] - p["common"]["R0"],
                          "infl_h": p["own"]["Hl"] - p["common"]["Hl"]}).dropna()
        r = {"sites_per_fold": g[g.design == "R0"].groupby("fold").sites.agg(["min", "max"]).values.tolist(),
             "gain_per_fold": t.groupby("fold").gain.mean().round(3).tolist()}
        for c in ("gain", "infl_h"):
            eq = t.groupby("seed")[c].mean()
            wt = t.groupby("seed").apply(lambda z: np.average(z[c], weights=z.sites))
            r[c] = {"equal_folds": round(eq.mean(), 4), "equal_positive": f"{(eq > 0).sum()}/10", "equal_sites": round(wt.mean(), 4), "sites_positive": f"{(wt > 0).sum()}/10"}
        res[w] = r
    (HERE / "results/posthoc_folds.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
