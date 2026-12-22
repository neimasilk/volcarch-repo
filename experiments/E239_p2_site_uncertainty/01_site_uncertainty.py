"""E239 (DESIGN.md): site-level uncertainty, leakage, sample size and single-block influence of P2's cleaned-set contrast.

usage: python 01_site_uncertainty.py boot_block|boot_site|leak|size|block [n_workers]
out:   results/<part>_raw.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import importlib.util
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
W = {}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def init():
    """Per worker: base module, sampling frame, the 378 compiled and the 161 cleaned presences (E217b's own filters)."""
    sys.path.insert(0, str(EXP / "E236_p2_presence_sensitivity"))
    import clean_sites
    base = load("base239", EXP / "E217_maxent_benchmark/01_maxent_benchmark.py")
    import sklearn.ensemble
    rf = sklearn.ensemble.RandomForestClassifier
    base.RandomForestClassifier = lambda **k: rf(**{**k, "n_jobs": 2})  # same forest; only the thread count changes
    F = base.FULL_COLS
    full = clean_sites._original_read_file(base.SITES_PATH)
    orig = base.gpd.read_file

    def presences(gdf):
        base.gpd.read_file = lambda *a, **k: gdf
        try:
            s = base.load_sites()
        finally:
            base.gpd.read_file = orig
        xy = np.column_stack([s.geometry.x, s.geometry.y])
        p = pd.DataFrame({c: base.sample_at_points(base.DEM_DIR / base.RASTER_FILES[c], xy) for c in F})
        p["x"], p["y"] = xy[:, 0], xy[:, 1]
        p = p.dropna(subset=F)
        return p[p["elevation"] > 0].reset_index(drop=True)

    allp, cl = presences(full), presences(clean_sites.clean(full))
    fr = base.build_frame()
    midx, midy = 0.5 * (fr.x.min() + fr.x.max()), 0.5 * (fr.y.min() + fr.y.max())
    fr["region_id"] = base.assign_regions(fr.x.to_numpy(), fr.y.to_numpy(), midx, midy)
    key = set(zip(cl.x, cl.y))
    removed = allp[[k not in key for k in zip(allp.x, allp.y)]].reset_index(drop=True)
    W.update(base=base, F=F, frame=fr, mid=(midx, midy), all=allp, clean=cl, removed=removed)


def background(kind, sites, n, rng):
    """kind R0/R1/H, drawn for the given sites: buffer, environmental distance and quota all come from `sites`."""
    base, F, fr = W["base"], W["F"], W["frame"]
    if kind == "R0":
        return base.draw_random(fr, n, rng)
    d, _ = cKDTree(sites[["x", "y"]].to_numpy()).query(fr[["x", "y"]].to_numpy(), k=1)
    buf = fr[d > base.SITE_BUFFER_M].reset_index(drop=True)
    if kind == "R1":
        return base.draw_random(buf, n, rng)
    mu, sd = sites[F].mean().to_numpy(float), sites[F].std().replace(0, 1.0).to_numpy(float)
    buf["zdist"] = np.sqrt((((buf[F].to_numpy(float) - mu) / sd) ** 2).sum(axis=1))
    reg = base.assign_regions(sites.x.to_numpy(), sites.y.to_numpy(), *W["mid"])
    prop = np.bincount(reg, minlength=4).astype(float)
    return base.draw_hybrid(buf, n, prop / prop.sum(), rng)


def auc(tr_p, bg, te_p, ev):
    base, F = W["base"], W["F"]
    X = np.vstack([tr_p[F], bg[F]]).astype(float)
    y = np.r_[np.ones(len(tr_p)), np.zeros(len(bg))].astype(int)
    Xt = np.vstack([te_p[F], ev[F]]).astype(float)
    yt = np.r_[np.ones(len(te_p)), np.zeros(len(ev))]
    return {a: float(roc_auc_score(yt, np.asarray(base.fit_predict(a, X, y, Xt)).ravel())) for a in base.ALGORITHMS}


def boot(args):
    unit, b = args
    base, P = W["base"], W["clean"]
    rng = np.random.default_rng(239_000 + b)
    u = base.assign_blocks(P.x.to_numpy(), P.y.to_numpy()) if unit == "block" else np.arange(len(P))
    uniq = np.unique(u)
    pick = rng.choice(uniq, len(uniq), replace=True)
    idx = np.concatenate([np.where(u == k)[0] for k in pick])
    inb, oob = P.iloc[idx].reset_index(drop=True), P[~np.isin(u, pick)].reset_index(drop=True)
    distinct = P.iloc[np.unique(idx)].reset_index(drop=True)
    if len(oob) < 15 or len(distinct) < 40:
        return [{"rep": b, "design": "skipped", "n_in": len(distinct), "n_oob": len(oob)}]
    n = len(P) * base.PSEUDOABSENCE_RATIO
    ev = base.draw_random(W["frame"], len(P) * 20, rng)
    out = []
    for name, kind, src in (("R0", "R0", inb), ("R1", "R1", inb), ("Hc", "H", inb), ("Hl", "H", P)):
        out.append({"rep": b, "design": name, "n_in": len(distinct), "n_oob": len(oob), **auc(inb, background(kind, src, n, rng), oob, ev)})
    return out


def cv(P, seed, designs, tag):
    """E217b's folds; Hc and R1 are redrawn per fold from training-fold sites, R0 and Hl once per seed as published."""
    base = W["base"]
    rng = np.random.default_rng(base.RANDOM_SEED + 1000 * seed)
    n = len(P) * base.PSEUDOABSENCE_RATIO
    ev = base.draw_random(W["frame"], len(P) * W["ratio"], rng)
    blk = lambda d: base.assign_blocks(d.x.to_numpy(), d.y.to_numpy())
    pb, eb = blk(P), blk(ev)
    r0 = background("R0", P, n, rng)
    uniq = np.unique(np.concatenate([pb, eb, blk(r0)]))  # one fold partition for every design of a seed (DESIGN, note 1)
    out = []
    for name in designs:
        fixed = r0 if name == "R0" else background("H", P, n, rng) if name == "Hl" else None
        got = []
        for test in np.array_split(uniq, base.N_FOLDS):
            tr, te, e = P[~np.isin(pb, test)], P[np.isin(pb, test)], ev[np.isin(eb, test)]
            if len(te) == 0 or len(e) == 0 or len(tr) == 0:
                continue
            bg = fixed if fixed is not None else background("R1" if name == "R1" else "H", tr.reset_index(drop=True), n, rng)
            got.append(auc(tr, bg[~np.isin(blk(bg), test)], te, e))
        out.append({**tag, "seed": seed, "design": name, "n": len(P), "folds": len(got), **pd.DataFrame(got).mean().to_dict()})
    return out


def run(job):
    kind, a = job
    if "ratio" not in W:
        W["ratio"] = load("m239", EXP / "E217_maxent_benchmark/02_matched_evaluation.py").EVAL_RATIO
    if kind in ("block", "site"):
        return boot((kind, a))
    if kind == "leak":
        return cv(W["clean"], a, ("R0", "R1", "Hc", "Hl"), {"set": "clean"})
    if kind == "size":
        what, s = a
        if what == "subset":
            P = W["all"].sample(n=len(W["clean"]), random_state=239_500 + s).reset_index(drop=True)
        else:
            P = W[what]
        return cv(P, s % 10 if what != "subset" else s, ("R0", "Hl"), {"set": what})
    blk, s = a  # leave one block out
    b = W["base"].assign_blocks(W["clean"].x.to_numpy(), W["clean"].y.to_numpy())
    P = W["clean"][b != np.unique(b)[blk]].reset_index(drop=True)
    return cv(P, s, ("R0", "Hc", "Hl"), {"left_out": int(np.unique(b)[blk]), "n_left_out": int((b == np.unique(b)[blk]).sum())})


JOBS = {"boot_block": [("block", b) for b in range(500)], "boot_site": [("site", b) for b in range(500)],
        "leak": [("leak", s) for s in range(10)],
        "size": [("size", ("subset", s)) for s in range(200)] + [("size", (w, s)) for w in ("clean", "all", "removed") for s in range(10)],
        "block": [("loo", (k, s)) for k in range(13) for s in range(5)]}

if __name__ == "__main__":
    part, nw = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = JOBS[part][:int(sys.argv[3])] if len(sys.argv) > 3 else JOBS[part]
    with ProcessPoolExecutor(nw, initializer=init) as ex:
        rows = [r for rs in ex.map(run, jobs, chunksize=1) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results" / (f"{part}_raw.csv" if len(sys.argv) <= 3 else f"smoke_{part}.csv"), index=False)
    print(part, len(df), "rows")
