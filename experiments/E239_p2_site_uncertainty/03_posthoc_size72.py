"""E239 post hoc (not in DESIGN.md): is the sign change without the 89-site block due to that block, or only to having 72 sites left?
40 random subsets of 72 of the 161 cleaned sites, one seed each, against the leave-out result. usage: python 03_posthoc_size72.py [n_workers]"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("e239", HERE / "01_site_uncertainty.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def one(s):
    m.W.setdefault("ratio", 5)
    P = m.W["clean"].sample(n=72, random_state=239_900 + s).reset_index(drop=True)
    return m.cv(P, s, ("R0", "Hc", "Hl"), {"set": "random72"})


def start():
    m.init()


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4, initializer=start) as ex:
        d = pd.DataFrame([r for rs in ex.map(one, range(40)) for r in rs])
    d.to_csv(HERE / "results/posthoc_size72_raw.csv", index=False)
    d["m"] = d[["maxent", "xgboost", "randomforest"]].mean(axis=1)
    p = d.pivot_table(index="seed", columns="design", values="m")
    for k, x in (("D1", p.Hc - p.R0), ("D3", p.Hl - p.R0)):
        print(k, "mean", round(x.mean(), 4), "sd", round(x.std(), 4), "positive", f"{(x > 0).sum()}/{len(x)}", "at or below -0.0613:", int((x <= -0.0613).sum()))
